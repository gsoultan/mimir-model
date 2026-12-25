//! Text as the Go tools print it.

/// A string in quotes, as Go's %q.
pub fn quote(s: &str) -> String {
    let mut q = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '\\' => q.extend(['\\', c]),
            '\n' => q += "\\n",
            '\r' => q += "\\r",
            '\t' => q += "\\t",
            '\x07' => q += "\\a",
            '\x08' => q += "\\b",
            '\x0B' => q += "\\v",
            '\x0C' => q += "\\f",
            '\0'..='\x1F' | '\x7F' => q += &format!("\\x{:02x}", c as u32),
            c if c.is_control() => q += &format!("\\u{:04x}", c as u32),
            c => q.push(c),
        }
    }
    q + "\""
}

/// Seconds since 1970 as a date and time.
pub fn utc(t: i64) -> String {
    // The civil calendar of a day count, in years that start in March.
    let (days, secs) = (t.div_euclid(86_400) + 719_468, t.rem_euclid(86_400));
    let (era, day) = (days.div_euclid(146_097), days.rem_euclid(146_097));
    let year = (day - day / 1460 + day / 36_524 - day / 146_096) / 365;
    let day = day - (365 * year + year / 4 - year / 100);
    let month = (5 * day + 2) / 153;
    let day = day - (153 * month + 2) / 5 + 1;
    let month = if month < 10 { month + 3 } else { month - 9 };
    let year = year + era * 400 + i64::from(month <= 2);
    let (h, m, s) = (secs / 3600, secs / 60 % 60, secs % 60);
    format!("{year:04}-{month:02}-{day:02} {h:02}:{m:02}:{s:02}Z")
}
