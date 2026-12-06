"""The diagnostic profiler must reproduce the literal card prompt and retain stall evidence."""
import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'skills/loom-benchmark/scripts/profile_requests.py'
ESSAY = 'Write a detailed 300-word essay about the history of the printing press.'


class ProfileRequests(unittest.TestCase):
    def run_profile(self, *args):
        calls = []

        def stream(url, model, messages, tokens, **kwargs):
            calls.append((messages[0]['content'], tokens, kwargs['timeout']))
            if kwargs.get('on_token'):
                for arrival in (1.0, 1.02, 4.02):
                    kwargs['on_token'](arrival)
            return dict(status=200, prompt_tokens=32, tokens=tokens, ttft=.2,
                        decode_tps=40, total=8, text='fixture')

        counters = iter({'draft_proposed_tokens': value} for value in (3, 9, 15))
        epochs = iter((100, 140))

        def server_draft_counters(url, model=None, fields=None):
            return {'completed_epochs': next(epochs)} if model else next(counters)
        bench = types.SimpleNamespace(doc=lambda n: 'doc', stream=stream,
                                      thinking_extra=lambda mode: {},
                                      server_draft_counters=server_draft_counters)
        output = io.StringIO()
        with patch.dict(sys.modules, {'bench_common': bench}), patch.object(sys, 'argv',
                [str(SCRIPT), 'http://fixture', 'model', 'dec', *args]), \
                patch.dict(os.environ, {k: '' for k in ('LOOM_PROFILE_LITERAL_DECODE',
                    'LOOM_PROFILE_TRACE_GAPS', 'LOOM_PROFILE_PROCESS_IO', 'LOOM_PROFILE_PERF_WARMUP')}, clear=False), \
                contextlib.redirect_stdout(output):
            runpy.run_path(str(SCRIPT), run_name='__main__')
        return calls, json.loads(output.getvalue())

    def test_literal_reproduces_perf_request_and_records_stream_stall(self):
        calls, result = self.run_profile('--literal-decode', '--tokens', '300', '--trace-gaps', '--timeout', '120')
        self.assertTrue(calls[0][0].startswith('[warm-up '))
        self.assertEqual(calls[1], (ESSAY, 300, 120.0))
        self.assertEqual(result['prompt_mode'], 'literal-perf')
        self.assertEqual(result['requests'][0]['max_stream_chunk_gap_s'], 3.0)
        self.assertEqual(result['requests'][0]['stream_chunk_gaps_s'], [.02, 3.0])
        self.assertEqual(result['requests'][0]['stream_chunk_arrivals_monotonic_ns'], [1000000000, 1020000000, 4020000000])
        self.assertEqual(result['draft']['draft_proposed_tokens'], 6)

    def test_perf_warmup_matches_essay_length_and_counts_its_work(self):
        calls, result = self.run_profile('--perf-warmup', '--literal-decode', '--tokens', '300')
        self.assertEqual(calls[0][1], 300)
        self.assertTrue(calls[0][0].endswith(ESSAY))
        self.assertNotEqual(calls[0][0], ESSAY)
        self.assertEqual(calls[1][0], ESSAY)
        self.assertEqual(result['warmup_mode'], 'perf-essay')
        self.assertEqual(result['warmup_draft']['draft_proposed_tokens'], 6)

    def run_profile_scenario(self, scenario, *args, doc_fn=None):
        calls = []

        def stream(url, model, messages, tokens, **kwargs):
            calls.append((messages[0]['content'], tokens, kwargs['timeout'], kwargs.get('extra')))
            if kwargs.get('on_token'):
                for arrival in (1.0, 1.02, 4.02):
                    kwargs['on_token'](arrival)
            return dict(status=200, prompt_tokens=32000, tokens=tokens, ttft=2.0,
                        decode_tps=40.0, total=8.0, text='fixture')

        counters = iter({'draft_proposed_tokens': value, 'draft_accepted_inputs': value // 2} for value in (3, 9, 15))
        epochs = iter((100, 140))

        def server_draft_counters(url, model=None, fields=None):
            return {'completed_epochs': next(epochs)} if model else next(counters)
        bench = types.SimpleNamespace(doc=doc_fn or (lambda n: f'DOC_{n}_' * 10), stream=stream,
                                      thinking_extra=lambda mode: {'chat_template_kwargs': {'enable_thinking': mode == 'on'}} if mode != 'template' else {},
                                      server_draft_counters=server_draft_counters)
        output = io.StringIO()
        with patch.dict(sys.modules, {'bench_common': bench}), patch.object(sys, 'argv',
                [str(SCRIPT), 'http://fixture', 'model', scenario, *args]), \
                patch.dict(os.environ, {k: '' for k in ('LOOM_PROFILE_LITERAL_DECODE',
                    'LOOM_PROFILE_TRACE_GAPS', 'LOOM_PROFILE_PROCESS_IO', 'LOOM_PROFILE_PERF_WARMUP',
                    'LOOM_PROFILE_TIMEOUT', 'LOOM_PROFILE_TEMPERATURE', 'LOOM_PROFILE_TOP_P',
                    'LOOM_PROFILE_TOP_K', 'LOOM_PROFILE_SEED', 'LOOM_PROFILE_THINKING',
                    'LOOM_PROFILE_SAMPLING_PRESET')}, clear=False), \
                contextlib.redirect_stdout(output):
            runpy.run_path(str(SCRIPT), run_name='__main__')
        return calls, json.loads(output.getvalue())

    def test_default_keeps_nonced_profile_prompt(self):
        calls, result = self.run_profile()
        self.assertTrue(calls[1][0].endswith(ESSAY))
        self.assertNotEqual(calls[1][0], ESSAY)
        self.assertEqual(calls[1][2], 300.0)
        self.assertNotIn('stream_chunk_gaps_s', result['requests'][0])
        self.assertEqual(result['completed_epochs'], 40)
        self.assertEqual(result['sampling'], {'temperature': 0.0, 'top_p': 1.0, 'top_k': 0, 'thinking': 'off'})

    def test_long_prefill_scenarios_defaults_and_explicit_sampling(self):
        for sc, expected_timeout, min_parts in (
            ('pf32k', 600.0, 0),
            ('pf64k', 900.0, 2),
            ('pf128k', 1200.0, 4),
            ('pf256k', 1800.0, 8),
        ):
            calls, result = self.run_profile_scenario(sc, '--temperature', '0.7', '--top-p', '0.8', '--top-k', '20', '--seed', '42')
            self.assertEqual(len(calls), 2, sc)  # warmup + 1 default rep
            self.assertEqual(calls[1][1], 2, sc)
            self.assertEqual(calls[1][2], expected_timeout, sc)
            self.assertEqual(calls[1][3]['temperature'], 0.7)
            self.assertEqual(calls[1][3]['top_p'], 0.8)
            self.assertEqual(calls[1][3]['top_k'], 20)
            self.assertEqual(calls[1][3]['seed'], 42)
            self.assertEqual(result['sampling'], {'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'seed': 42, 'thinking': 'off'})
            self.assertEqual(result['requests'][0]['prefill_tps'], 16000.0)
            self.assertEqual(result['completed_epochs'], 40)
            if min_parts:
                self.assertIn(f'[part {min_parts}]', calls[1][0], sc)

    def test_long_decode_scenarios_and_acceptance(self):
        for sc, expected_timeout in (('dec32k', 600.0), ('dec64k', 900.0), ('dec128k', 1200.0), ('dec256k', 1800.0)):
            calls, result = self.run_profile_scenario(sc, '--tokens', '128')
            self.assertEqual(len(calls), 2, sc)
            self.assertEqual(calls[1][1], 128, sc)
            self.assertEqual(calls[1][2], expected_timeout, sc)
            self.assertEqual(result['scenario'], sc)
            self.assertAlmostEqual(result['acceptance'], 0.5)

    def test_streams4_32k_concurrent_steady_state(self):
        calls, result = self.run_profile_scenario('streams4_32k', '--tokens', '128')
        self.assertEqual(len(calls), 5)  # warmup + 4 streams
        self.assertEqual(result['streams'], 4)
        self.assertEqual(len(result['requests']), 4)
        self.assertEqual(result['per_stream_tokens'], [128, 128, 128, 128])
        self.assertEqual(result['per_stream_events'], [3, 3, 3, 3])
        self.assertAlmostEqual(result['window_s'], 3.02)
        self.assertIsNotNone(result['agg_tps'])
        self.assertGreater(result['agg_tps'], 0)

    def test_unsloth_sampling_presets(self):
        calls, res_t = self.run_profile_scenario('dec32k', '--sampling-preset', 'unsloth-think')
        self.assertEqual(calls[1][3]['temperature'], 1.0)
        self.assertEqual(calls[1][3]['top_p'], 0.95)
        self.assertEqual(calls[1][3]['top_k'], 20)
        self.assertEqual(calls[1][3]['seed'], 42)
        self.assertEqual(calls[1][3]['chat_template_kwargs'], {'enable_thinking': True})
        self.assertEqual(res_t['sampling']['preset'], 'unsloth-think')
        self.assertEqual(res_t['sampling']['unsupported_params'], ['min_p=0'])

        calls, res_nt = self.run_profile_scenario('dec32k', '--sampling-preset', 'unsloth-nothink', '--seed', '123')
        self.assertEqual(calls[1][3]['temperature'], 0.7)
        self.assertEqual(calls[1][3]['top_p'], 0.80)
        self.assertEqual(calls[1][3]['top_k'], 20)
        self.assertEqual(calls[1][3]['seed'], 123)
        self.assertEqual(calls[1][3]['chat_template_kwargs'], {'enable_thinking': False})
        self.assertEqual(res_nt['sampling']['preset'], 'unsloth-nothink')
        self.assertEqual(res_nt['sampling']['unsupported_params'], ['presence_penalty=1.5'])


@unittest.skipIf(os.name == 'nt', 'DevLab Bash runs on Linux')
class CaptureFailure(unittest.TestCase):
    def test_server_start_failure_remains_an_error_instead_of_zero_captures(self):
        source = (SCRIPT.parents[3] / '.github/scripts/devlab_perf.sh').read_text()
        block = source[source.index('    profile|trace|observe)'):source.index('    probe)')]
        with tempfile.TemporaryDirectory() as work:
            code = ('declare -A res; kind=trace; p1=test; p2=dec; s=trace:test:dec; '
                    f'out={work}; serve_alone() {{ return 1; }}; '
                    'case "$kind" in\n' + block + '\nesac\nprintf "%s" "${res[$s]}"')
            result = subprocess.run(['bash', '-c', code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, 'ERROR: diagnostic request failed')


if __name__ == '__main__':
    unittest.main()
