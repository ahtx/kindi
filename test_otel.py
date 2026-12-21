"""Deterministic unit tests for the built-in OpenTelemetry exporter (kindi/otel.py).

The exporter is standard-library only and off unless an OTLP endpoint is configured. These tests run with no GPU and
no network access: every ``Telemetry`` gets an injected ``env`` dict, and the one test that would otherwise flush over
HTTP on ``close()`` stubs ``urllib.request.urlopen`` in the ``kindi.otel.urllib.request`` namespace.
"""
import unittest

import kindi.otel as otel


def _attr_map(attributes):
    """OTLP attribute list -> {key: plain value}, unwrapping the *Value wrappers."""
    result = {}
    for item in attributes:
        value = item["value"]
        for key in ("stringValue", "intValue", "doubleValue", "boolValue"):
            if key in value:
                value = value[key]
                break
        result[item["key"]] = value
    return result


class _FakeResponse(object):
    def read(self):
        return b""

    def close(self):
        pass


def _fake_urlopen(request, timeout=None):
    return _FakeResponse()


class SignalEndpointsTest(unittest.TestCase):
    def test_empty_env(self):
        self.assertEqual(otel._signal_endpoints({}), (None, None))

    def test_base_only(self):
        self.assertEqual(
            otel._signal_endpoints({"OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4318"}),
            ("http://collector:4318/v1/traces", "http://collector:4318/v1/metrics"),
        )

    def test_base_trailing_slash(self):
        self.assertEqual(
            otel._signal_endpoints({"OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4318/"}),
            ("http://collector:4318/v1/traces", "http://collector:4318/v1/metrics"),
        )

    def test_explicit_endpoints_override_base(self):
        env = {
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4318",
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://traces:4318/custom",
            "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT": "http://metrics:4318/custom",
        }
        self.assertEqual(
            otel._signal_endpoints(env),
            ("http://traces:4318/custom", "http://metrics:4318/custom"),
        )

    def test_only_traces_endpoint(self):
        env = {"OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://traces:4318/custom"}
        self.assertEqual(otel._signal_endpoints(env), ("http://traces:4318/custom", None))


class ParseResourceAttributesTest(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(otel._parse_resource_attributes(""), {})
        self.assertEqual(otel._parse_resource_attributes(None), {})

    def test_pairs(self):
        self.assertEqual(otel._parse_resource_attributes("a=b,c=d"), {"a": "b", "c": "d"})

    def test_skips_entries_without_equals(self):
        self.assertEqual(otel._parse_resource_attributes("a=b,bad,c=d"), {"a": "b", "c": "d"})

    def test_trims_whitespace(self):
        self.assertEqual(
            otel._parse_resource_attributes(" a = b , c=d "),
            {"a": "b", "c": "d"},
        )

    def test_value_may_contain_equals(self):
        self.assertEqual(otel._parse_resource_attributes("a=b=c"), {"a": "b=c"})


class ResourceAttributesTest(unittest.TestCase):
    def test_service_name_sets_service_dot_name(self):
        attrs = otel._resource_attributes({"OTEL_SERVICE_NAME": "myservice"})
        self.assertEqual(attrs["service.name"], "myservice")

    def test_service_name_defaults_to_kindi(self):
        attrs = otel._resource_attributes({})
        self.assertEqual(attrs["service.name"], "kindi")

    def test_service_version_from_package(self):
        attrs = otel._resource_attributes({})
        if otel.__version__:
            self.assertEqual(attrs["service.version"], str(otel.__version__))
        else:
            self.assertNotIn("service.version", attrs)

    def test_resource_attributes_merged(self):
        attrs = otel._resource_attributes({
            "OTEL_SERVICE_NAME": "myservice",
            "OTEL_RESOURCE_ATTRIBUTES": "deployment=test,region=us-east",
        })
        self.assertEqual(attrs["deployment"], "test")
        self.assertEqual(attrs["region"], "us-east")
        self.assertEqual(attrs["service.name"], "myservice")


class HistogramTest(unittest.TestCase):
    def test_observe(self):
        histogram = otel._Histogram([0.5, 1.0, 2.0])
        for value in (0.3, 0.5, 1.0, 2.0, 3.0):
            histogram.observe(value)
        self.assertEqual(histogram.count, 5)
        self.assertAlmostEqual(histogram.sum, 6.8)
        self.assertEqual(histogram.counts, [2, 1, 1, 1])


class TelemetryDisabledTest(unittest.TestCase):
    def test_disabled_without_endpoint(self):
        telemetry = otel.Telemetry(env={})
        try:
            self.assertFalse(telemetry.enabled)
            self.assertEqual((telemetry.traces_endpoint, telemetry.metrics_endpoint), (None, None))
            telemetry.record_completion(
                model_id="mymodel", request_model="req-model", response_id="resp-1",
                started_at=0.0, ended_at=1.0, input_tokens=1, output_tokens=2,
            )
            telemetry.record_failure(
                model_id="mymodel", request_model="req-model", response_id="resp-2",
                started_at=0.0, ended_at=1.0, error_type="ValueError",
            )
            self.assertEqual(telemetry._pending_spans, [])
            self.assertEqual(telemetry._series, {})
        finally:
            telemetry.close()


class TelemetryEnabledTest(unittest.TestCase):
    def test_records_spans_and_metrics_synchronously(self):
        env = {
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4318/",
            "OTEL_SERVICE_NAME": "kindi-test",
            "OTEL_RESOURCE_ATTRIBUTES": "deployment=test,region=us-east",
        }
        original_urlopen = otel.urllib.request.urlopen
        otel.urllib.request.urlopen = _fake_urlopen
        telemetry = None
        try:
            telemetry = otel.Telemetry(env=env, metrics_interval=3600.0, timeout=0.5)
            self.assertTrue(telemetry.enabled)
            self.assertEqual(telemetry.traces_endpoint, "http://collector:4318/v1/traces")
            self.assertEqual(telemetry.metrics_endpoint, "http://collector:4318/v1/metrics")

            telemetry.record_completion(
                model_id="mymodel", request_model="req-model", response_id="resp-123",
                started_at=100.0, ended_at=101.5, ttft_s=0.25,
                input_tokens=10, output_tokens=20, cached_tokens=5,
                finish_reasons=["stop"],
            )
            telemetry.record_failure(
                model_id="mymodel", request_model="req-model", response_id="resp-fail",
                started_at=200.0, ended_at=200.1, error_type="ValueError",
            )

            # Two spans queued, one OK completion and one error.
            self.assertEqual(len(telemetry._pending_spans), 2)
            ok_span, err_span = telemetry._pending_spans
            self.assertEqual(ok_span["name"], "chat mymodel")
            self.assertEqual(ok_span["status"]["code"], otel.STATUS_CODE_OK)
            self.assertEqual(err_span["status"]["code"], otel.STATUS_CODE_ERROR)
            ok_attrs = _attr_map(ok_span["attributes"])
            self.assertEqual(ok_attrs["gen_ai.operation.name"], "chat")
            self.assertEqual(ok_attrs["gen_ai.response.id"], "resp-123")
            err_attrs = _attr_map(err_span["attributes"])
            self.assertEqual(err_attrs["error.type"], "ValueError")

            # Five histogram series: duration, time-to-first-chunk and three token types.
            series = list(telemetry._series.values())
            self.assertEqual(len(series), 5)
            self.assertEqual(
                {entry["name"] for entry in series},
                {otel.DURATION_METRIC, otel.TTFT_METRIC, otel.TOKEN_METRIC},
            )
            token_series = [entry for entry in series if entry["name"] == otel.TOKEN_METRIC]
            self.assertEqual(len(token_series), 3)
            self.assertEqual(
                {entry["attributes"]["gen_ai.token.type"] for entry in token_series},
                {"input", "output", "cached"},
            )
            input_series = next(
                entry for entry in token_series
                if entry["attributes"]["gen_ai.token.type"] == "input"
            )
            self.assertEqual(input_series["histogram"].count, 1)
            self.assertEqual(input_series["histogram"].sum, 10.0)
            self.assertEqual(input_series["histogram"].counts[2], 1)  # 10 sits in the (4, 16] bucket

            traces_payload = telemetry._traces_payload(telemetry._pending_spans)
            self.assertIn("resourceSpans", traces_payload)
            self.assertEqual(len(traces_payload["resourceSpans"]), 1)
            resource_spans = traces_payload["resourceSpans"][0]
            self.assertIn("resource", resource_spans)
            self.assertEqual(len(resource_spans["scopeSpans"]), 1)
            scope_spans = resource_spans["scopeSpans"][0]
            self.assertIn("scope", scope_spans)
            self.assertEqual(len(scope_spans["spans"]), 2)

            metrics_payload = telemetry._metrics_payload_locked(1000000000)
            self.assertIsNotNone(metrics_payload)
            self.assertIn("resourceMetrics", metrics_payload)
            resource_metrics = metrics_payload["resourceMetrics"]
            self.assertEqual(len(resource_metrics), 1)
            resource_attrs = _attr_map(resource_metrics[0]["resource"]["attributes"])
            self.assertEqual(resource_attrs["service.name"], "kindi-test")
            self.assertEqual(resource_attrs["deployment"], "test")
            self.assertEqual(resource_attrs["region"], "us-east")

            self.assertEqual(len(resource_metrics[0]["scopeMetrics"]), 1)
            metrics = resource_metrics[0]["scopeMetrics"][0]["metrics"]
            self.assertEqual(
                [metric["name"] for metric in metrics],
                sorted([otel.DURATION_METRIC, otel.TTFT_METRIC, otel.TOKEN_METRIC]),
            )
            for metric in metrics:
                self.assertEqual(metric["histogram"]["aggregationTemporality"], 2)

            duration_metric = next(m for m in metrics if m["name"] == otel.DURATION_METRIC)
            self.assertEqual(duration_metric["unit"], "s")
            self.assertEqual(len(duration_metric["histogram"]["dataPoints"]), 1)
            duration_point = duration_metric["histogram"]["dataPoints"][0]
            self.assertEqual(duration_point["count"], "1")
            self.assertAlmostEqual(duration_point["sum"], 1.5)

            ttft_metric = next(m for m in metrics if m["name"] == otel.TTFT_METRIC)
            self.assertEqual(ttft_metric["unit"], "s")
            self.assertAlmostEqual(ttft_metric["histogram"]["dataPoints"][0]["sum"], 0.25)

            token_metric = next(m for m in metrics if m["name"] == otel.TOKEN_METRIC)
            self.assertEqual(token_metric["unit"], "{token}")
            self.assertEqual(len(token_metric["histogram"]["dataPoints"]), 3)
            for point in token_metric["histogram"]["dataPoints"]:
                self.assertEqual(point["count"], "1")
                self.assertEqual(len(point["bucketCounts"]), len(otel.TOKEN_BOUNDS) + 1)
                self.assertEqual(len(point["explicitBounds"]), len(otel.TOKEN_BOUNDS))
        finally:
            if telemetry is not None:
                telemetry.close()
            otel.urllib.request.urlopen = original_urlopen


if __name__ == "__main__":
    unittest.main()
