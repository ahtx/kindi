"""Built-in OpenTelemetry OTLP/HTTP JSON telemetry for the Kindi server.

Standard library only. Telemetry is off unless an OTLP endpoint is configured with the standard environment
variables:

  OTEL_EXPORTER_OTLP_ENDPOINT          base URL; spans go to <base>/v1/traces and metrics to <base>/v1/metrics
  OTEL_EXPORTER_OTLP_TRACES_ENDPOINT   explicit traces URL (used as given)
  OTEL_EXPORTER_OTLP_METRICS_ENDPOINT  explicit metrics URL (used as given)
  OTEL_SERVICE_NAME                    resource service.name (default "kindi")
  OTEL_RESOURCE_ATTRIBUTES             comma-separated key=value resource attributes

Traces are one span per completed chat request (metadata only: no prompt or response content). Metrics are
cumulative histograms in the OpenTelemetry gen_ai naming that the monitoring stack already ingests:
gen_ai.client.token.usage, gen_ai.client.operation.duration and gen_ai.client.operation.time_to_first_chunk.

All network I/O happens on one daemon thread with short timeouts; recording a request only updates local state
under a lock. Export failures are logged once per failing signal and never reach request handling.
"""
import atexit
import json
import os
import sys
import threading
import time
import urllib.request

try:
    from . import __version__
except Exception:  # noqa: BLE001 - importable on its own
    __version__ = None


TOKEN_METRIC = "gen_ai.client.token.usage"
DURATION_METRIC = "gen_ai.client.operation.duration"
TTFT_METRIC = "gen_ai.client.operation.time_to_first_chunk"

TOKEN_BOUNDS = [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576]
DURATION_BOUNDS = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0]
TTFT_BOUNDS = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0]

METRIC_DESCRIPTIONS = {
    TOKEN_METRIC: "Number of input, output and cached prompt tokens used.",
    DURATION_METRIC: "GenAI chat operation duration in seconds.",
    TTFT_METRIC: "Time from request receipt to the first content chunk in seconds.",
}

STATUS_CODE_OK = 1
STATUS_CODE_ERROR = 2


def _stderr_log(message):
    try:
        sys.stderr.write(message + "\n")
        sys.stderr.flush()
    except Exception:  # noqa: BLE001 - logging must never matter
        pass


def _now_ns(when=None):
    return int((time.time() if when is None else when) * 1000000000.0)


def _int_value(value):
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _any_value(value):
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, (list, tuple)):
        return {"arrayValue": {"values": [_any_value(item) for item in value]}}
    return {"stringValue": "" if value is None else str(value)}


def _attributes(attributes):
    return [{"key": str(key), "value": _any_value(attributes[key])} for key in sorted(attributes)]


def _parse_resource_attributes(raw):
    attributes = {}
    for part in (raw or "").split(","):
        part = part.strip()
        if not part or "=" not in part:
            continue
        key, value = part.split("=", 1)
        key, value = key.strip(), value.strip()
        if key:
            attributes[key] = value
    return attributes


def _resource_attributes(env):
    attributes = _parse_resource_attributes(env.get("OTEL_RESOURCE_ATTRIBUTES"))
    service_name = (env.get("OTEL_SERVICE_NAME") or "").strip()
    if service_name:
        attributes["service.name"] = service_name
    elif not attributes.get("service.name"):
        attributes["service.name"] = "kindi"
    if not attributes.get("service.version") and __version__:
        attributes["service.version"] = str(__version__)
    return attributes


def _signal_endpoints(env):
    """(traces_url, metrics_url) from the standard OTLP endpoint variables; None disables a signal."""
    base = (env.get("OTEL_EXPORTER_OTLP_ENDPOINT") or "").strip()
    traces = (env.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") or "").strip()
    metrics = (env.get("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT") or "").strip()
    if not traces and base:
        traces = base.rstrip("/") + "/v1/traces"
    if not metrics and base:
        metrics = base.rstrip("/") + "/v1/metrics"
    return (traces or None), (metrics or None)


class _Histogram(object):
    __slots__ = ("bounds", "counts", "count", "sum")

    def __init__(self, bounds):
        self.bounds = list(bounds)
        self.counts = [0] * (len(self.bounds) + 1)
        self.count = 0
        self.sum = 0.0

    def observe(self, value):
        value = float(value)
        self.count += 1
        self.sum += value
        for index, bound in enumerate(self.bounds):
            if value <= bound:
                self.counts[index] += 1
                return
        self.counts[-1] += 1


class Telemetry(object):
    """Records completed chat requests as OTLP spans and cumulative OTLP histograms."""

    def __init__(self, env=None, log=None, metrics_interval=5.0, timeout=3.0):
        if env is None:
            env = os.environ
        self._log = log if log is not None else _stderr_log
        self.metrics_interval = float(metrics_interval)
        self.timeout = float(timeout)
        self.traces_endpoint, self.metrics_endpoint = _signal_endpoints(env)
        self.enabled = bool(self.traces_endpoint or self.metrics_endpoint)
        self.resource_attributes = _resource_attributes(env)
        self._cond = threading.Condition()
        self._pending_spans = []
        self._series = {}
        self._start_ns = _now_ns()
        self._stopped = False
        self._warned = set()
        self._warn_lock = threading.Lock()
        self._thread = None
        if self.enabled:
            self._thread = threading.Thread(target=self._loop, name="kindi-otel")
            self._thread.daemon = True
            self._thread.start()
            try:
                atexit.register(self.close)
            except Exception:  # noqa: BLE001
                pass

    def _scope(self):
        version = str(__version__) if __version__ else "unknown"
        return {"name": "kindi", "version": version}

    def _new_span(self, model_id, attrs, start_ns, end_ns, status_code, status_message=None):
        trace_id = os.urandom(16).hex()
        span_id = os.urandom(8).hex()
        span = {
            "traceId": trace_id,
            "spanId": span_id,
            "name": "chat %s" % model_id,
            "kind": 3,
            "startTimeUnixNano": str(start_ns),
            "endTimeUnixNano": str(end_ns),
            "attributes": _attributes(attrs),
            "status": {"code": status_code},
        }
        if status_message:
            span["status"]["message"] = status_message
        return span

    def _observe_locked(self, model_attrs, duration_s, ttft_s, input_tokens, output_tokens, cached_tokens):
        self._observe_metric_locked(DURATION_METRIC, "s", duration_s, model_attrs, DURATION_BOUNDS)
        if ttft_s is not None:
            self._observe_metric_locked(TTFT_METRIC, "s", ttft_s, model_attrs, TTFT_BOUNDS)
        for token_type, value in (("input", input_tokens), ("output", output_tokens),
                                  ("cached", cached_tokens)):
            attrs = dict(model_attrs)
            attrs["gen_ai.token.type"] = token_type
            self._observe_metric_locked(TOKEN_METRIC, "{token}", value, attrs, TOKEN_BOUNDS)

    def _observe_metric_locked(self, name, unit, value, attrs, bounds):
        attrs = dict((str(key), str(value)) for key, value in attrs.items())
        key = (name, tuple(sorted(attrs.items())))
        series = self._series.get(key)
        if series is None:
            series = {"name": name, "unit": unit, "attributes": attrs, "histogram": _Histogram(bounds)}
            self._series[key] = series
        series["histogram"].observe(value)

    def _traces_payload(self, spans):
        return {
            "resourceSpans": [{
                "resource": {"attributes": _attributes(self.resource_attributes)},
                "scopeSpans": [{"scope": self._scope(), "spans": spans}],
            }]
        }

    def _metrics_payload_locked(self, now_ns):
        if not self._series:
            return None
        by_name = {}
        for series in self._series.values():
            by_name.setdefault(series["name"], []).append(series)
        metrics = []
        for name in sorted(by_name):
            entries = by_name[name]
            points = []
            for series in sorted(entries, key=lambda item: tuple(sorted(item["attributes"].items()))):
                histogram = series["histogram"]
                points.append({
                    "attributes": _attributes(series["attributes"]),
                    "startTimeUnixNano": str(self._start_ns),
                    "timeUnixNano": str(now_ns),
                    "count": str(histogram.count),
                    "sum": histogram.sum,
                    "bucketCounts": [str(count) for count in histogram.counts],
                    "explicitBounds": list(histogram.bounds),
                })
            metrics.append({
                "name": name,
                "unit": entries[0]["unit"],
                "description": METRIC_DESCRIPTIONS.get(name, ""),
                "histogram": {
                    "aggregationTemporality": 2,
                    "dataPoints": points,
                },
            })
        return {
            "resourceMetrics": [{
                "resource": {"attributes": _attributes(self.resource_attributes)},
                "scopeMetrics": [{"scope": self._scope(), "metrics": metrics}],
            }]
        }

    def record_completion(self, model_id, request_model, response_id, started_at, ended_at,
                          ttft_s=None, input_tokens=0, output_tokens=0, cached_tokens=0,
                          finish_reasons=None):
        """Record one completed chat request (span plus cumulative histogram observations)."""
        if not self.enabled:
            return
        try:
            start_ns = _now_ns(started_at)
            end_ns = _now_ns(ended_at)
            if end_ns < start_ns:
                end_ns = start_ns
            duration_s = (end_ns - start_ns) / 1000000000.0
            if ttft_s is not None:
                ttft_s = float(ttft_s)
                if ttft_s < 0:
                    ttft_s = None
            input_tokens = _int_value(input_tokens)
            output_tokens = _int_value(output_tokens)
            cached_tokens = _int_value(cached_tokens)
            request_model = str(request_model or model_id)
            response_model = str(model_id)
            if finish_reasons is None:
                reasons = []
            elif isinstance(finish_reasons, (list, tuple)):
                reasons = [str(reason) for reason in finish_reasons if reason is not None]
            else:
                reasons = [str(finish_reasons)]
            base_attrs = {
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": "kindi",
                "gen_ai.request.model": request_model,
                "gen_ai.response.model": response_model,
            }
            span = None
            if self.traces_endpoint:
                attrs = dict(base_attrs)
                attrs.update({
                    "gen_ai.response.id": str(response_id),
                    "gen_ai.usage.input_tokens": input_tokens,
                    "gen_ai.usage.output_tokens": output_tokens,
                    "gen_ai.usage.cache_read.input_tokens": cached_tokens,
                    "gen_ai.response.finish_reasons": reasons,
                })
                if ttft_s is not None:
                    attrs["gen_ai.response.time_to_first_chunk"] = ttft_s
                    attrs["ttft_ms"] = ttft_s * 1000.0
                span = self._new_span(response_model, attrs, start_ns, end_ns, STATUS_CODE_OK)
            with self._cond:
                changed = False
                if span is not None:
                    self._pending_spans.append(span)
                    changed = True
                if self.metrics_endpoint:
                    self._observe_locked(base_attrs, duration_s, ttft_s,
                                         input_tokens, output_tokens, cached_tokens)
                    changed = True
                if changed:
                    self._cond.notify()
        except Exception:  # noqa: BLE001 - telemetry must never break a request
            pass

    def record_failure(self, model_id, request_model, response_id, started_at, ended_at,
                       error_type=None):
        """Record a failed chat request as an error span without any prompt/response content."""
        if not self.enabled or not self.traces_endpoint:
            return
        try:
            start_ns = _now_ns(started_at)
            end_ns = _now_ns(ended_at)
            if end_ns < start_ns:
                end_ns = start_ns
            attrs = {
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": "kindi",
                "gen_ai.request.model": str(request_model or model_id),
                "gen_ai.response.model": str(model_id),
                "gen_ai.response.id": str(response_id),
                "error.type": str(error_type or "error"),
            }
            span = self._new_span(str(model_id), attrs, start_ns, end_ns, STATUS_CODE_ERROR,
                                  str(error_type or "error"))
            with self._cond:
                self._pending_spans.append(span)
                self._cond.notify()
        except Exception:  # noqa: BLE001 - telemetry must never break a request
            pass

    def _warn_failure(self, signal, url, exc):
        with self._warn_lock:
            if signal in self._warned:
                return
            self._warned.add(signal)
        try:
            self._log("[kindi] otel %s export to %s failed: %s: %s (further errors suppressed until a success)"
                      % (signal, url, type(exc).__name__, exc))
        except Exception:  # noqa: BLE001
            pass

    def _clear_failure(self, signal):
        with self._warn_lock:
            self._warned.discard(signal)

    def _post(self, url, payload, signal):
        try:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            request = urllib.request.Request(url, data=body, headers={
                "Content-Type": "application/json",
                "User-Agent": "kindi-otel/%s" % (str(__version__) if __version__ else "unknown"),
            })
        except Exception as exc:  # noqa: BLE001
            self._warn_failure(signal, url, exc)
            return
        try:
            response = urllib.request.urlopen(request, timeout=self.timeout)
            try:
                response.read()
            finally:
                close = getattr(response, "close", None)
                if close is not None:
                    close()
        except Exception as exc:  # noqa: BLE001
            close = getattr(exc, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass
            self._warn_failure(signal, url, exc)
            return
        self._clear_failure(signal)

    def _loop(self):
        next_metrics = time.time() + self.metrics_interval
        while True:
            with self._cond:
                if self._stopped and not self._pending_spans:
                    break
                if not self._pending_spans and not self._stopped:
                    wait = next_metrics - time.time()
                    if wait > 0.0:
                        self._cond.wait(wait)
                spans = self._pending_spans
                self._pending_spans = []
                now = time.time()
                metrics_payload = None
                due = now >= next_metrics or self._stopped
                if due:
                    if self.metrics_endpoint and self._series:
                        metrics_payload = self._metrics_payload_locked(_now_ns(now))
                    next_metrics = now + self.metrics_interval
            if spans and self.traces_endpoint:
                self._post(self.traces_endpoint, self._traces_payload(spans), "traces")
            if metrics_payload is not None:
                self._post(self.metrics_endpoint, metrics_payload, "metrics")
            with self._cond:
                if self._stopped and not self._pending_spans:
                    break

    def close(self, timeout=0.5):
        """Stop the exporter thread, waiting at most timeout seconds so an exit is never blocked."""
        if not self.enabled or self._stopped:
            return
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
