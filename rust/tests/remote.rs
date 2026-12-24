//! Reads files from servers that answer well, late, wrongly and not at all.
#![cfg(feature = "remote")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use mim::interp::{Program, Until};
use mim::remote::{is_url, Http, HttpOptions, Options, Remote, S3};
use mim::{Code, File};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/");

fn model() -> Vec<u8> {
    mim::read(format!("{ROOT}onnx/tiny-cnn.mim")).unwrap()
}

struct Request {
    /// The first line without the version, such as `GET /m.mim`.
    line: String,
    headers: Vec<(String, String)>,
}

impl Request {
    fn read(from: &mut impl BufRead) -> Option<Request> {
        let mut lines = from.lines().map_while(Result::ok);
        let line = lines.next()?.strip_suffix(" HTTP/1.1")?.to_string();
        let headers = lines.take_while(|l| !l.is_empty()).map(|l| {
            let (name, value) = l.split_once(": ").unwrap();
            (name.to_ascii_lowercase(), value.to_string())
        });
        let headers = headers.collect();
        Some(Request { line, headers })
    }

    fn get(&self, name: &str) -> Option<&str> {
        let h = self.headers.iter().find(|h| h.0 == name);
        h.map(|h| h.1.as_str())
    }

    fn range(&self) -> (usize, usize) {
        let r = self.get("range").unwrap().strip_prefix("bytes=").unwrap();
        let (a, b) = r.split_once('-').unwrap();
        (a.parse().unwrap(), b.parse().unwrap())
    }

    /// The right answer to a range request.
    fn answer(&self, file: &[u8], to: &mut dyn Write) -> bool {
        let (a, b) = self.range();
        let head = format!(
            "HTTP/1.1 206 Partial Content\r\nETag: \"v1\"\r\nContent-Range: bytes {a}-{b}/{}\r\nContent-Length: {}\r\n\r\n",
            file.len(),
            b + 1 - a
        );
        to.write_all(head.as_bytes()).is_ok() && to.write_all(&file[a..=b]).is_ok()
    }
}

/// Answers requests, and says whether the connection stays open.
type Answer = dyn Fn(&Request, &mut dyn Write) -> bool + Send + Sync;

struct Server {
    url: String,
    connections: Arc<AtomicUsize>,
    lines: Arc<Mutex<Vec<String>>>,
}

/// Serves until the test process ends.
fn serve(answer: impl Fn(&Request, &mut dyn Write) -> bool + Send + Sync + 'static) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let answer: Arc<Answer> = Arc::new(answer);
    let connections = Arc::new(AtomicUsize::new(0));
    let lines = Arc::new(Mutex::new(vec![]));
    let (count, log) = (connections.clone(), lines.clone());
    thread::spawn(move || {
        for tcp in listener.incoming().map_while(Result::ok) {
            count.fetch_add(1, SeqCst);
            let (answer, log) = (answer.clone(), log.clone());
            thread::spawn(move || {
                let mut to = tcp.try_clone().unwrap();
                let mut from = BufReader::new(tcp);
                while let Some(r) = Request::read(&mut from) {
                    log.lock().unwrap().push(r.line.clone());
                    if !answer(&r, &mut to) {
                        break;
                    }
                }
            });
        }
    });
    Server {
        url,
        connections,
        lines,
    }
}

fn quick() -> HttpOptions {
    HttpOptions {
        stall: Duration::from_millis(300),
        retries: 1,
        ..HttpOptions::default()
    }
}

fn open(url: &str, http: HttpOptions, options: Options) -> mim::Result<Remote> {
    let until = Until::default();
    let source = Http::open(url, http, &until)?;
    Remote::with_source(Box::new(source), options, &until)
}

#[test]
fn a_model_is_read_as_it_is_needed() {
    let bytes = model();
    let local = File::parse(&bytes).unwrap();
    let served = bytes.clone();
    let sent = Arc::new(AtomicUsize::new(0));
    let count = sent.clone();
    let server = serve(move |r, to| {
        let (a, b) = r.range();
        count.fetch_add(b + 1 - a, SeqCst);
        assert!(a == 0 || r.get("if-match") == Some("\"v1\""));
        r.answer(&served, to)
    });
    let until = Until::default();
    let options = Options {
        chunk: 512,
        concurrency: 4,
        gap: 0,
        ..Options::default()
    };
    let mut r = open(&server.url, HttpOptions::default(), options).unwrap();

    // All but the weights is there, and they were not sent.
    let f = r.file().unwrap();
    assert_eq!(f.num_tensors(), local.num_tensors());
    f.graph().unwrap();
    assert!(f.weights().iter().all(|b| *b == 0));
    assert!(sent.load(SeqCst) + local.weights().len() <= bytes.len() + 1);

    let first = local.tensor_at(0).unwrap();
    let data = r.tensor(first.name, &until).unwrap();
    assert_eq!(data, local.tensor_data(&first));
    assert!(!r.is_complete());
    let (before, fetched) = (sent.load(SeqCst), r.bytes_fetched());
    r.fetch(&[first.name, first.name], &until).unwrap();
    assert_eq!((sent.load(SeqCst), r.bytes_fetched()), (before, fetched));
    let e = r.fetch(&["no such tensor"], &until).unwrap_err();
    assert_eq!(e.code(), Code::NotFound);

    r.fetch_graph(&until).unwrap();
    Program::load(&r.file().unwrap()).unwrap();
    r.fetch_all(&until).unwrap();
    assert!(r.is_complete());
    r.file().unwrap().verify_hashes().unwrap();
    // No byte of a tensor was sent twice, over few connections.
    assert!(sent.load(SeqCst) <= bytes.len() + 1);
    assert!(server.connections.load(SeqCst) <= 5);
    // The padding between tensors is zeros, and was never asked for.
    assert!(r.into_bytes() == bytes);
}

#[test]
fn answers_in_other_forms_are_read() {
    let bytes = model();
    // In chunks of odd sizes, after an early hint, a few bytes at a time.
    let served = bytes.clone();
    let chunked = serve(move |r, to| {
        let (a, b) = r.range();
        let mut text = format!(
            "HTTP/1.1 103 Early Hints\r\nLink: x\r\n\r\nHTTP/1.1 206 OK\r\ncontent-range: bytes {a}-{b}/{}\r\nTransfer-Encoding: chunked\r\n\r\n",
            served.len()
        )
        .into_bytes();
        for c in served[a..=b].chunks(777) {
            text.extend_from_slice(format!("{:x};x=y\r\n", c.len()).as_bytes());
            text.extend_from_slice(c);
            text.extend_from_slice(b"\r\n");
        }
        text.extend_from_slice(b"0\r\n\r\n");
        text.chunks(100).all(|c| to.write_all(c).is_ok())
    });
    // Without a length, and closed after each answer.
    let served = bytes.clone();
    let closing = serve(move |r, to| {
        let (a, b) = r.range();
        let head = format!(
            "HTTP/1.0 206 OK\r\nContent-Range: bytes {a}-{b}/{}\r\n\r\n",
            served.len()
        );
        let _ = to.write_all(head.as_bytes());
        let _ = to.write_all(&served[a..=b]);
        false
    });
    // Closed after each answer, though it says nothing of it.
    let served = bytes.clone();
    let leaving = serve(move |r, to| r.answer(&served, to) && false);
    // Every other request fails.
    let served = bytes.clone();
    let turn = AtomicUsize::new(0);
    let flaky = serve(move |r, to| match turn.fetch_add(1, SeqCst) % 2 {
        0 => {
            let _ = to.write_all(b"HTTP/1.1 503 Busy\r\nContent-Length: 0\r\n\r\n");
            true
        }
        _ => r.answer(&served, to),
    });
    for server in [chunked, closing, leaving, flaky] {
        let options = Options {
            concurrency: 1,
            ..Options::default()
        };
        let mut r = open(&server.url, HttpOptions::default(), options).unwrap();
        r.fetch_all(&Until::default()).unwrap();
        r.file().unwrap().verify_hashes().unwrap();
    }
}

#[test]
fn redirects_are_followed_without_the_secrets() {
    let bytes = model();
    let served = bytes.clone();
    let store = serve(move |r, to| {
        assert_eq!((r.get("authorization"), r.get("x-token")), (None, None));
        assert_eq!(r.line, "GET /store/m.mim?key=1");
        r.answer(&served, to)
    });
    let target = format!("{}/store/m.mim?key=1", store.url);
    let hub = serve(move |r, to| {
        assert_eq!(r.get("authorization"), Some("Basic YTpi"));
        assert_eq!(r.get("x-token"), Some("t"));
        let to_where = match r.line.as_str() {
            "GET /m.mim" => "next/m.mim",
            _ => &target,
        };
        let text =
            format!("HTTP/1.1 302 Found\r\nLocation: {to_where}\r\nContent-Length: 5\r\n\r\nthere");
        to.write_all(text.as_bytes()).is_ok()
    });
    let options = HttpOptions {
        headers: vec![("X-Token".into(), "t".into())],
        ..HttpOptions::default()
    };
    let url = format!("{}/m.mim", hub.url.replace("//", "//a:b@"));
    let one = Options {
        concurrency: 1,
        ..Options::default()
    };
    let mut r = open(&url, options, one).unwrap();
    r.fetch_all(&Until::default()).unwrap();
    r.file().unwrap().verify_hashes().unwrap();
    // The connections to both servers were kept.
    assert_eq!(hub.connections.load(SeqCst), 1);
    assert_eq!(store.connections.load(SeqCst), 1);

    let round = serve(|_, to| {
        to.write_all(b"HTTP/1.1 301 x\r\nLocation: /\r\nContent-Length: 0\r\n\r\n")
            .is_ok()
    });
    let e = open(&round.url, quick(), Options::default()).unwrap_err();
    assert!(e.detail().contains("too many redirects"), "{e}");
    assert_eq!(round.lines.lock().unwrap().len(), 11);
}

/// Every way of answering wrongly is an error, and soon.
#[test]
fn bad_servers_are_given_up() {
    let start = Instant::now();
    let fixed = |text: &'static [u8]| {
        serve(move |_, to| {
            let _ = to.write_all(text);
            true
        })
    };
    for (text, want) in [
        (
            &b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\nx"[..],
            "does not answer range requests",
        ),
        (b"HTTP/1.1 404 No\r\n\r\n", "answered 404"),
        (b"HTTP/1.1 500 No\r\n\r\n", "answered 500"),
        (b"HTTP/1.1 302 x\r\n\r\n", "nowhere"),
        (b"HTTP/1.1 302 x\r\nLocation: ftp://x/\r\n\r\n", "not an http"),
        (b"HTTP/1.1 206 x\r\n\r\n", "Content-Range"),
        (
            b"HTTP/1.1 206 x\r\nContent-Range: bytes 1-1/9\r\n\r\nx",
            "sent bytes 1-1 for 0-0",
        ),
        (
            b"HTTP/1.1 206 x\r\nContent-Range: bytes 0-0/9\r\nContent-Length: 2\r\n\r\nxx",
            "length",
        ),
        (
            b"HTTP/1.1 206 x\r\nContent-Range: bytes 0-0/9\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nxx",
            "longer",
        ),
        (
            b"HTTP/1.1 206 x\r\nContent-Range: bytes 0-0/9\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
            "shorter",
        ),
        (
            b"HTTP/1.1 206 x\r\nContent-Range: bytes 0-0/9\r\nTransfer-Encoding: chunked\r\n\r\n-1\r\nx",
            "not HTTP/1.1",
        ),
        (b"SSH-2.0-x\r\n\r\n", "not HTTP/1.1"),
        // Says no more, in the head or before the body.
        (b"HTTP/1.1 206 x\r\nContent-", "took too long"),
        (
            b"HTTP/1.1 206 x\r\nContent-Range: bytes 0-0/9\r\nContent-Length: 1\r\n\r\n",
            "took too long",
        ),
    ] {
        let server = fixed(text);
        let e = open(&server.url, quick(), Options::default()).unwrap_err();
        assert_eq!(e.code(), Code::Io);
        assert!(e.detail().contains(want), "{want}: {e}");
    }
    // A head without an end, sent as fast as it is read, and one that comes
    // a byte at a time.
    let endless = serve(|_, to| {
        let _ = to.write_all(b"HTTP/1.1 206 x\r\nA: ");
        while to.write_all(&[b'a'; 1000]).is_ok() {}
        false
    });
    let e = open(&endless.url, quick(), Options::default()).unwrap_err();
    assert!(e.detail().contains("not HTTP/1.1"), "{e}");
    let trickle = serve(|_, to| {
        let _ = to.write_all(b"HTTP/1.1 206 x\r\nA: ");
        while to.write_all(b"a").is_ok() {
            thread::sleep(Duration::from_millis(20));
        }
        false
    });
    let e = open(&trickle.url, quick(), Options::default()).unwrap_err();
    assert!(e.detail().contains("took too long"), "{e}");
    // Nobody there.
    let gone = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/?secret", gone.local_addr().unwrap());
    drop(gone);
    let e = open(&url, quick(), Options::default()).unwrap_err();
    assert_eq!(e.code(), Code::Io);
    assert!(!e.to_string().contains("secret"), "{e}");
    assert!(start.elapsed() < Duration::from_secs(20));

    for (name, value) in [("a b", ""), ("", ""), ("a", "x\r\nb: c")] {
        let options = HttpOptions {
            headers: vec![(name.into(), value.into())],
            ..quick()
        };
        assert!(Http::open(&url, options, &Until::default()).is_err());
    }
}

#[test]
fn a_file_that_changes_is_an_error() {
    let bytes = model();
    // Another length, another tag, and a server that says so itself.
    for way in 0..3 {
        let served = bytes.clone();
        let turn = AtomicUsize::new(0);
        let server = serve(move |r, to| {
            let n = turn.fetch_add(1, SeqCst);
            let (a, b) = r.range();
            let head = match way {
                0 => format!("206 x\r\nContent-Range: bytes {a}-{b}/{}", served.len() + n),
                1 => format!(
                    "206 x\r\nETag: W/\"{n}\"\r\nContent-Range: bytes {a}-{b}/{}",
                    served.len()
                ),
                _ if n == 0 => format!(
                    "206 x\r\nETag: \"0\"\r\nContent-Range: bytes {a}-{b}/{}",
                    served.len()
                ),
                _ => "412 x".into(),
            };
            let _ = to.write_all(format!("HTTP/1.1 {head}\r\n\r\n").as_bytes());
            let _ = to.write_all(&served[a..=b]);
            false
        });
        let e = open(&server.url, quick(), Options::default()).unwrap_err();
        assert!(e.detail().contains("changed"), "{way}: {e}");
    }
}

#[test]
fn a_read_stops_when_it_is_told_to() {
    let bytes = model();
    let served = bytes.clone();
    // The index comes, the weights do not.
    let weights = File::parse(&bytes).unwrap().preamble().data_offset as usize;
    let server = serve(move |r, to| {
        if r.range().0 < weights {
            return r.answer(&served, to);
        }
        thread::sleep(Duration::from_secs(60));
        false
    });
    let mut r = open(&server.url, HttpOptions::default(), Options::default()).unwrap();
    let start = Instant::now();
    let late = Until {
        deadline: Some(start + Duration::from_millis(200)),
        ..Until::default()
    };
    assert_eq!(r.fetch_all(&late).unwrap_err().code(), Code::Stopped);
    let stop = AtomicBool::new(false);
    let stopped = Until {
        stop: Some(&stop),
        ..Until::default()
    };
    thread::scope(|s| {
        s.spawn(|| {
            thread::sleep(Duration::from_millis(200));
            stop.store(true, SeqCst);
        });
        assert_eq!(r.fetch_all(&stopped).unwrap_err().code(), Code::Stopped);
    });
    assert!(start.elapsed() < Duration::from_secs(5));
    assert!(!r.is_complete());
}

#[test]
fn s3_requests_are_signed() {
    let bytes = model();
    let server = serve(move |r, to| {
        assert_eq!(r.line, "GET /models/team%20a/m.mim");
        let auth = r.get("authorization").unwrap();
        assert!(auth.starts_with("AWS4-HMAC-SHA256 Credential=key/"));
        assert_eq!(r.get("x-amz-security-token"), Some("tok"));
        assert_eq!(
            auth.contains("host;if-match;range"),
            r.range().0 + r.range().1 > 0
        );
        r.answer(&bytes, to)
    });
    let until = Until::default();
    let s3 = S3 {
        bucket: "models".into(),
        key: "team a/m.mim".into(),
        region: "auto".into(),
        endpoint: format!("{}/", server.url),
        access_key_id: "key".into(),
        secret_access_key: "secret".into(),
        session_token: "tok".into(),
    };
    let source = s3.clone().open(HttpOptions::default(), &until).unwrap();
    let mut r = Remote::with_source(Box::new(source), Options::default(), &until).unwrap();
    r.fetch_all(&until).unwrap();
    r.file().unwrap().verify_hashes().unwrap();
    let without = S3 {
        secret_access_key: String::new(),
        ..s3
    };
    assert!(without.open(HttpOptions::default(), &until).is_err());
    assert!(is_url("s3://b/k") && is_url("http://x") && !is_url("C:/http://x"));
}

fn tool(exe: &str, args: &[&str], env: &[(&str, &str)]) -> Output {
    let mut c = Command::new(exe);
    for name in ["HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "SSL_CERT_FILE"] {
        c.env_remove(name).env_remove(name.to_ascii_lowercase());
    }
    c.args(args).envs(env.iter().copied()).output().unwrap()
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

const INSPECT: &str = env!("CARGO_BIN_EXE_mim-inspect");

#[test]
fn the_tools_read_urls() {
    let path = format!("{ROOT}onnx/tiny-cnn.mim");
    let bytes = model();
    let served = bytes.clone();
    let server = serve(move |r, to| r.answer(&served, to));
    let url = format!("{}/m.mim", server.url);
    for args in [&["-graph", "-meta"][..], &["-verify"]] {
        let [a, b] = [&path, &url].map(|from| {
            let out = tool(INSPECT, &[args, &[from]].concat(), &[]);
            assert!(out.status.success(), "{out:?}");
            text(&out.stdout)
        });
        assert_eq!(a, b);
    }
    // Through a proxy, which finds the host.
    let served = bytes.clone();
    let proxy = serve(move |r, to| {
        assert_eq!(r.line, "GET http://model.test/m.mim");
        assert_eq!(r.get("host"), Some("model.test"));
        assert_eq!(r.get("proxy-authorization"), Some("Basic dTpw"));
        r.answer(&served, to)
    });
    let address = proxy.url.replace("//", "//u:p@");
    let args = ["-verify", "http://model.test/m.mim"];
    let out = tool(INSPECT, &args, &[("http_proxy", &address)]);
    assert!(out.status.success(), "{out:?}");

    // A graph that is no language model is fetched, and refused.
    let run = env!("CARGO_BIN_EXE_mim-run");
    let out = tool(run, &["-m", &url, "-p", "a"], &[]);
    assert_eq!(out.status.code(), Some(1));
    let gguf = std::fs::read(format!("{ROOT}llama/tiny-q4km.gguf")).unwrap();
    let mut s = mim::import::parse(&gguf).unwrap();
    let o = mim::import::LlamaOptions {
        context: 64,
        ..Default::default()
    };
    mim::import::build_llama(&mut s, &o).unwrap();
    let llama = s.to_vec(true).unwrap();
    let local = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("remote.mim");
    std::fs::write(&local, &llama).unwrap();
    let server = serve(move |r, to| r.answer(&llama, to));
    let [a, b] = [local.to_str().unwrap(), &server.url].map(|m| {
        let out = tool(run, &["-m", m, "-p", "Once upon a time", "-n", "8"], &[]);
        assert!(out.status.success(), "{out:?}");
        text(&out.stdout)
    });
    assert_eq!(a, b);
    if cfg!(not(feature = "tls")) {
        let out = tool(INSPECT, &["https://localhost:1/"], &[]);
        assert_eq!(out.status.code(), Some(1));
    }
}

/// `tests/tls` has the certificate of an authority of our own, and one by it
/// for `localhost` and `model.test`. Their keys are made from fixed seeds
/// here, as they protect nothing.
#[cfg(feature = "tls")]
#[test]
fn https_checks_who_answers() {
    use rustls::pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer};
    use std::io::Read;
    use std::net::TcpStream;
    const FOLDER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/tls/");
    let mut key = b"\x30\x2e\x02\x01\x00\x30\x05\x06\x03\x2b\x65\x70\x04\x22\x04\x20".to_vec();
    key.extend_from_slice(&[7; 32]);
    let cert = CertificateDer::from_pem_file(format!("{FOLDER}srv.pem")).unwrap();
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let config = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(vec![cert], PrivateKeyDer::Pkcs8(key.into()))
        .unwrap();
    let config = Arc::new(config);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let bytes = Arc::new(model());
    let served = bytes.clone();
    // It is the server, and, when asked to CONNECT, a proxy to itself.
    thread::spawn(move || {
        for mut tcp in listener.incoming().map_while(Result::ok) {
            let (config, bytes) = (config.clone(), served.clone());
            thread::spawn(move || {
                let mut first = [0];
                if tcp.peek(&mut first).is_ok() && first == *b"C" {
                    // Byte by byte, so nothing of the handshake is taken.
                    let mut head = vec![];
                    while !head.ends_with(b"\r\n\r\n") {
                        tcp.read_exact(&mut first).unwrap();
                        head.push(first[0]);
                    }
                    assert!(head.starts_with(b"CONNECT model.test:443 HTTP/1.1\r\n"));
                    tcp.write_all(b"HTTP/1.1 200 OK\r\n\r\n").unwrap();
                }
                let tls = rustls::ServerConnection::new(config).unwrap();
                let tls: rustls::StreamOwned<_, TcpStream> = rustls::StreamOwned::new(tls, tcp);
                let mut both = BufReader::new(tls);
                while let Some(r) = Request::read(&mut both) {
                    if !r.answer(&bytes, both.get_mut()) {
                        break;
                    }
                    let _ = both.get_mut().flush();
                }
            });
        }
    });
    let ca = format!("{FOLDER}ca.pem");
    let trust = ("SSL_CERT_FILE", ca.as_str());
    let url = format!("https://localhost:{port}/m.mim");
    let out = tool(INSPECT, &["-verify", &url], &[trust]);
    assert!(out.status.success(), "{out:?}");
    let proxy = format!("http://127.0.0.1:{port}");
    let args = ["-verify", "https://model.test/m.mim"];
    let out = tool(INSPECT, &args, &[trust, ("HTTPS_PROXY", &proxy)]);
    assert!(out.status.success(), "{out:?}");
    // An authority that nobody trusts, and a name that is not the server's.
    let wrong = format!("https://127.0.0.1:{port}/m.mim");
    for (url, env) in [(&url, &[][..]), (&wrong, &[trust])] {
        let start = Instant::now();
        let out = tool(INSPECT, &[url], env);
        assert_eq!(out.status.code(), Some(1));
        assert!(text(&out.stderr).contains("certificate"), "{out:?}");
        assert!(start.elapsed() < Duration::from_secs(5));
    }
    for bad in [
        "/none.pem",
        concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"),
    ] {
        let out = tool(INSPECT, &[&url], &[("SSL_CERT_FILE", bad)]);
        assert!(text(&out.stderr).contains("SSL_CERT_FILE"), "{out:?}");
    }
}

#[test]
fn downloads_are_kept() {
    let dir = std::env::temp_dir().join(format!("mim-kept-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let until = Until::default();
    let file = model();
    // The version, with quotes, the server names; it can be changed.
    let tag = Arc::new(Mutex::new("\"1\""));
    let (sent, now) = (file.clone(), tag.clone());
    let s = serve(move |r, to| {
        let (a, b) = r.range();
        let head = format!(
            "HTTP/1.1 206 x\r\nETag: {}\r\nContent-Range: bytes {a}-{b}/{}\r\nContent-Length: {}\r\n\r\n",
            now.lock().unwrap(),
            sent.len(),
            b + 1 - a
        );
        to.write_all(head.as_bytes()).is_ok() && to.write_all(&sent[a..=b]).is_ok()
    });
    let url = format!("{}/m.mim", s.url);
    let requests = || std::mem::take(&mut *s.lines.lock().unwrap()).len();
    let get = |url: &str| mim::remote::download(url, &dir, &until).unwrap();

    let first = get(&url);
    assert_eq!(std::fs::read(&first).unwrap(), file);
    assert!(requests() > 1);
    assert_eq!(get(&url), first);
    assert_eq!(requests(), 1, "only the version is asked for");
    // Another query is another file, and so is another version.
    assert_ne!(get(&format!("{url}?v=2")), first);
    *tag.lock().unwrap() = "\"2\"";
    let second = get(&url);
    assert_ne!(second, first);
    // A copy of the wrong length is not used.
    std::fs::write(&second, b"cut").unwrap();
    assert_eq!(get(&url), second);
    assert_eq!(std::fs::read(&second).unwrap(), file);
    // A weak tag promises nothing.
    *tag.lock().unwrap() = "W/\"2\"";
    let weak = get(&url);
    requests();
    assert_eq!(get(&url), weak);
    assert!(requests() > 1);

    // Many at once, all with the whole file and none in another's way.
    *tag.lock().unwrap() = "\"3\"";
    thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| assert_eq!(std::fs::read(get(&url)).unwrap(), file));
        }
    });
    let names = std::fs::read_dir(&dir).unwrap();
    let names: Vec<_> = names.map(|e| e.unwrap().path()).collect();
    assert_eq!(names.len(), 5, "{names:?}");
    assert!(names.iter().all(|n| n.extension().unwrap() == "mim"));
    std::fs::remove_dir_all(&dir).unwrap();

    // What is no model is not kept.
    let s = serve(|r, to| r.answer(&[7; 5000], to));
    let failed = mim::remote::download(&s.url, &dir, &until);
    failed.unwrap_err();
    assert!(!dir.exists());
}
