"""Bounded retry support for HTTP response and token-stream writes.

Only retries transport conditions that can be retried without replaying bytes.
The helper sends from an explicit offset using socket.send(), so short writes
cannot cause already-sent bytes to be duplicated.
"""
from __future__ import annotations

import errno
import logging
import socket
import ssl
import time
from typing import Any

logger = logging.getLogger("koboldcpp.stream_write_retry")

DEFAULT_STREAM_WRITE_RETRIES = 3
MAX_STREAM_WRITE_RETRIES = 10
DEFAULT_STREAM_WRITE_TIMEOUT_SECONDS = 1.0
MAX_STREAM_WRITE_TIMEOUT_SECONDS = 4.0
RETRY_HEADER = "X-KoboldCpp-Stream-Write-Retries"

_RETRYABLE_ERRNOS = {
    errno.EINTR,
    errno.EAGAIN,
    getattr(errno, "EWOULDBLOCK", errno.EAGAIN),
    getattr(errno, "ENOBUFS", -1),
    getattr(errno, "ETIMEDOUT", -1),
}
_RETRYABLE_WINERRORS = {10004, 10035, 10055, 10060}


class StreamWriteRetryExhausted(TimeoutError):
    """A response could not be written after the configured retry budget."""


def retry_count_from_headers(headers: Any, default: int = DEFAULT_STREAM_WRITE_RETRIES) -> int:
    """Read a bounded per-request retry count; absent/invalid values use default."""
    try:
        raw = headers.get(RETRY_HEADER, default)
        value = int(raw)
    except (AttributeError, TypeError, ValueError):
        value = int(default)
    return max(0, min(value, MAX_STREAM_WRITE_RETRIES))


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (InterruptedError, BlockingIOError, socket.timeout, TimeoutError)):
        return True
    if isinstance(exc, (ssl.SSLWantReadError, ssl.SSLWantWriteError)):
        return True
    if isinstance(exc, OSError):
        return (
            getattr(exc, "errno", None) in _RETRYABLE_ERRNOS
            or getattr(exc, "winerror", None) in _RETRYABLE_WINERRORS
        )
    return False


def _partial_bytes(exc: BaseException) -> int:
    """Preserve progress reported by a partial nonblocking write exception."""
    try:
        return max(0, int(getattr(exc, "characters_written", 0) or 0))
    except (TypeError, ValueError):
        return 0


def write_socket_payload(
    connection: Any,
    writer: Any,
    payload: bytes | bytearray | memoryview,
    *,
    retries: int = DEFAULT_STREAM_WRITE_RETRIES,
    base_timeout: float = DEFAULT_STREAM_WRITE_TIMEOUT_SECONDS,
    max_timeout: float = MAX_STREAM_WRITE_TIMEOUT_SECONDS,
) -> int:
    """Write an entire response without replaying bytes already accepted by TCP.

    The timeout grows exponentially (1s, 2s, 4s by default). A successful
    partial send advances the byte offset and resets the consecutive retry
    counter. Broken/reset/aborted connections are deliberately not retried:
    the peer has gone away and the same HTTP stream cannot be resumed safely.
    """
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    view = memoryview(payload)
    if view.nbytes == 0:
        return 0

    retry_limit = max(0, min(int(retries), MAX_STREAM_WRITE_RETRIES))
    base_timeout = max(0.05, float(base_timeout))
    max_timeout = max(base_timeout, float(max_timeout))

    # HTTP headers are emitted through the buffered writer. Flush them before
    # switching to explicit-offset socket.send() for the response body.
    writer.flush()

    original_timeout = connection.gettimeout()
    offset = 0
    retries_used = 0
    try:
        while offset < view.nbytes:
            # Initial attempt uses the base timeout. The three retries then
            # use 1s, 2s, and 4s respectively by default.
            timeout = min(
                base_timeout * (2 ** max(0, retries_used - 1)) if retries_used else base_timeout,
                max_timeout,
            )
            connection.settimeout(timeout)
            try:
                sent = connection.send(view[offset:])
                if sent is None or sent <= 0:
                    raise BrokenPipeError("Socket closed while writing HTTP response")
                offset += sent
                # A successful short write is progress; only consecutive
                # no-progress interruptions consume the retry budget.
                retries_used = 0
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                raise
            except OSError as exc:
                if not _is_retryable(exc):
                    raise
                partial = _partial_bytes(exc)
                if partial:
                    offset = min(view.nbytes, offset + partial)
                if retries_used >= retry_limit:
                    raise StreamWriteRetryExhausted(
                        f"HTTP response write failed after {retry_limit} retries "
                        f"({offset}/{view.nbytes} bytes sent): {exc}"
                    ) from exc
                retries_used += 1
                if isinstance(exc, (InterruptedError, BlockingIOError, ssl.SSLWantReadError, ssl.SSLWantWriteError)):
                    time.sleep(min(base_timeout * (2 ** (retries_used - 1)), max_timeout))
                logger.warning(
                    "Transient HTTP write interruption; retry %d/%d in up to %.1fs "
                    "(%d/%d bytes sent): %s",
                    retries_used, retry_limit,
                    min(base_timeout * (2 ** (retries_used - 1)), max_timeout),
                    offset, view.nbytes, exc,
                )
                continue
    finally:
        try:
            connection.settimeout(original_timeout)
        except OSError:
            pass

    return offset


class StreamWriteRetryMixin:
    """HTTP handler mixin used by KoboldCpp's regular and proxy handlers."""

    def _write_http_bytes(self, payload: bytes | bytearray | memoryview | str) -> bool:
        retries = retry_count_from_headers(getattr(self, "headers", None))
        try:
            write_socket_payload(
                self.connection,
                self.wfile,
                payload,
                retries=retries,
            )
            return True
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
            if getattr(self, "_stream_write_active", False):
                raise
            logger.debug("HTTP peer disconnected before the response body was delivered")
            return False
        except StreamWriteRetryExhausted:
            self.close_connection = True
            if getattr(self, "_stream_write_active", False):
                raise
            logger.warning("HTTP response could not be delivered after transient write retries")
            return False
