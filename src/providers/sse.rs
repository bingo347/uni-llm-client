//! Server-Sent Events and newline-delimited JSON stream helpers.

use futures_util::{Stream, StreamExt};

use crate::error::UniError;

/// Decodes an SSE stream into `data:` payloads.
///
/// Consecutive `data:` lines of one event are joined with `\n`. Lines with
/// other fields (`event:`, `id:`, `retry:`) and comments are skipped. The
/// `[DONE]` sentinel is passed through; callers filter it as they see fit.
/// A final event without a trailing blank line is flushed at end of stream.
pub fn sse_payloads<S, T>(
    provider: &'static str,
    source: S,
) -> impl Stream<Item = Result<String, UniError>> + Send
where
    S: Stream<Item = Result<T, reqwest::Error>> + Send,
    T: AsRef<[u8]> + Send,
{
    async_stream::try_stream! {
        let mut source = Box::pin(source);
        // Byte buffer: complete lines are cut at `\n`, so multi-byte UTF-8
        // characters may span chunk boundaries without being corrupted.
        let mut buf: Vec<u8> = Vec::new();
        let mut pending: Vec<String> = Vec::new();
        while let Some(chunk) = source.as_mut().next().await {
            let chunk = chunk.map_err(|e| UniError::Transport { provider, source: e })?;
            buf.extend_from_slice(chunk.as_ref());
            while let Some(payload) = take_payload(&mut buf, &mut pending) {
                yield payload;
            }
        }
        // Flush a final event that lacks its terminating blank line.
        while let Some(payload) = take_payload(&mut buf, &mut pending) {
            yield payload;
        }
        if !pending.is_empty() {
            yield std::mem::take(&mut pending).join("\n");
        }
    }
}

/// Splits a newline-delimited JSON stream into individual JSON lines.
pub fn ndjson_lines<S, T>(
    provider: &'static str,
    source: S,
) -> impl Stream<Item = Result<String, UniError>> + Send
where
    S: Stream<Item = Result<T, reqwest::Error>> + Send,
    T: AsRef<[u8]> + Send,
{
    async_stream::try_stream! {
        let mut source = Box::pin(source);
        // Byte buffer; see `sse_payloads` for why bytes are buffered.
        let mut buf: Vec<u8> = Vec::new();
        while let Some(chunk) = source.as_mut().next().await {
            let chunk = chunk.map_err(|e| UniError::Transport { provider, source: e })?;
            buf.extend_from_slice(chunk.as_ref());
            while let Some(line) = take_line(&mut buf) {
                if !line.is_empty() {
                    yield line;
                }
            }
        }
        // Flush a final line that lacks its terminating newline.
        if !buf.is_empty() {
            let line = String::from_utf8_lossy(&buf).into_owned();
            if !line.is_empty() {
                yield line;
            }
        }
    }
}

/// Extracts one complete SSE event payload from the buffer, if present.
fn take_payload(buf: &mut Vec<u8>, pending: &mut Vec<String>) -> Option<String> {
    while let Some(line) = take_line(buf) {
        if line.is_empty() {
            if !pending.is_empty() {
                return Some(std::mem::take(pending).join("\n"));
            }
            continue;
        }
        if let Some(data) = line.strip_prefix("data:") {
            pending.push(data.strip_prefix(' ').unwrap_or(data).to_owned());
        }
        // comment / event / id / retry lines are ignored
    }
    None
}

/// Removes and returns the next line (without the newline) from the buffer.
fn take_line(buf: &mut Vec<u8>) -> Option<String> {
    let newline = buf.iter().position(|byte| *byte == b'\n')?;
    let mut line: Vec<u8> = buf.drain(..=newline).collect();
    line.pop(); // drop the newline itself
    if line.last() == Some(&b'\r') {
        line.pop();
    }
    Some(String::from_utf8_lossy(&line).into_owned())
}

#[cfg(test)]
mod tests {
    use futures_util::{StreamExt, stream, stream::TryStreamExt};

    use super::{ndjson_lines, sse_payloads};

    #[tokio::test]
    async fn parses_single_line_events() {
        let chunks = vec![
            Ok::<_, reqwest::Error>(b"data: {\"a\":1}\n\ndata: {\"a\":2}\n\n".to_vec()),
            Ok(b"data: [DONE]\n\n".to_vec()),
        ];
        let payloads: Vec<_> = sse_payloads("test", stream::iter(chunks))
            .filter_map(|item| {
                let done = matches!(&item, Ok(s) if s == "[DONE]");
                async move { (!done).then_some(item) }
            })
            .try_collect()
            .await
            .unwrap();
        assert_eq!(payloads, vec![r#"{"a":1}"#, r#"{"a":2}"#]);
    }

    #[tokio::test]
    async fn joins_multiline_data() {
        let chunks = vec![Ok::<_, reqwest::Error>(
            b"data: line1\ndata: line2\n\n".to_vec(),
        )];
        let payloads: Vec<_> = sse_payloads("test", stream::iter(chunks))
            .try_collect()
            .await
            .unwrap();
        assert_eq!(payloads, vec!["line1\nline2"]);
    }

    #[tokio::test]
    async fn flushes_final_event_without_blank_line() {
        // Two `data:` lines without a blank line between them form a single
        // multiline event, flushed at end of stream.
        let chunks = vec![Ok::<_, reqwest::Error>(
            b"data: {\"a\":1}\ndata: {\"b\":2}\n".to_vec(),
        )];
        let payloads: Vec<_> = sse_payloads("test", stream::iter(chunks))
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            payloads,
            vec![r#"{"a":1}"#.to_owned() + "\n" + r#"{"b":2}"#].as_slice()
        );
    }

    #[tokio::test]
    async fn handles_utf8_split_across_chunks() {
        let full = "data: щёлк\n\n".as_bytes();
        // Split inside the two-byte `щ` character.
        let chunks = vec![
            Ok::<_, reqwest::Error>(full[..7].to_vec()),
            Ok(full[7..].to_vec()),
        ];
        let payloads: Vec<_> = sse_payloads("test", stream::iter(chunks))
            .try_collect()
            .await
            .unwrap();
        assert_eq!(payloads, vec!["щёлк"]);
    }

    #[tokio::test]
    async fn parses_ndjson_lines() {
        let chunks = vec![
            Ok::<_, reqwest::Error>(b"{\"a\":1}\n{\"a\":2}\n".to_vec()),
            Ok(b"{\"a\":3}\n".to_vec()),
        ];
        let lines: Vec<_> = ndjson_lines("test", stream::iter(chunks))
            .try_collect()
            .await
            .unwrap();
        assert_eq!(lines, vec![r#"{"a":1}"#, r#"{"a":2}"#, r#"{"a":3}"#]);
    }

    #[tokio::test]
    async fn ndjson_flushes_final_line_without_newline() {
        let chunks = vec![Ok::<_, reqwest::Error>(b"{\"a\":1}\n{\"a\":2}".to_vec())];
        let lines: Vec<_> = ndjson_lines("test", stream::iter(chunks))
            .try_collect()
            .await
            .unwrap();
        assert_eq!(lines, vec![r#"{"a":1}"#, r#"{"a":2}"#]);
    }
}
