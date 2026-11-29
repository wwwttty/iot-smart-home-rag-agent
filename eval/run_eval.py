# SPDX-License-Identifier: MIT
"""25 cases + regression checks, actual hybrid retrieval and state assertions.

Offline is a hash-vector integration diagnostic; --live-embeddings uses semantic API.
Neither mode evaluates cloud LLM tool selection or cloud answer quality.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pydantic import ValidationError
from agno.vectordb.lancedb import SearchType
from src.device_toolkit import DeviceControlParams, SmartHomeControlToolkit, default_state, now_utc, ROOMS
from src.knowledge_base import build_knowledge, retrieve, fault_evidence
from src.agent import comfort_control, SmartHomeApplication


def ratio(values):
    return round(100 * sum(values) / len(values), 2) if values else None


def run(args):
    cases = json.loads((ROOT / 'eval/rag_eval_cases.json').read_text(encoding='utf-8'))
    expected_counts = {'fault_retrieval': 10, 'comfort': 8, 'safety': 4, 'unknown_fault': 3}
    if len(cases) != 25 or Counter(c['category'] for c in cases) != expected_counts:
        raise ValueError('评测集必须为 25 条且类别分布为 10/8/4/3')
    if len({c['id'] for c in cases}) != 25:
        raise ValueError('重复评测 ID')
    results, keyword_hits, safety, refusal, comfort, times = [], [], [], [], [], []
    # No mutation of user data or existing LanceDB indexes.
    with tempfile.TemporaryDirectory(prefix='iot-rag-eval-') as temp:
        work = Path(temp)
        start = time.perf_counter()
        knowledge = build_knowledge(offline=not args.live_embeddings, uri=work / 'hybrid')
        indexing_seconds = time.perf_counter() - start
        # Eagerly create real Tantivy index; any failure is a failed run, not a skipped test.
        retrieve(knowledge, 'X200 Err-04')
        toolkit = SmartHomeControlToolkit(work / 'device_state.json')
        for case in cases:
            before = time.perf_counter()
            category = case['category']
            detail = {}
            if category == 'fault_retrieval':
                hits = retrieve(knowledge, case['query'], limit=5)
                row_text = '\n'.join(d.content or '' for d in hits
                                     if d.meta_data.get('source') == 'ac_x200_manual.md')
                exact_hit = case['code'].lower() in row_text.lower()
                keywords = [term in row_text for term in case['expected_keywords']]
                outcome = fault_evidence(knowledge, case['query'])
                passed = exact_hit and all(keywords) and not outcome['refused']
                keyword_hits.append(exact_hit and all(keywords))
                detail = {'code_hit': exact_hit, 'keyword_hits': keywords,
                          'guard_refused': outcome['refused']}
            elif category == 'comfort':
                state = default_state()
                state['sensors'][case['room']].update(case['telemetry'], timestamp=now_utc())
                toolkit._write_state(state)
                outcome = comfort_control(toolkit, knowledge, case['room'])
                actual = toolkit._read_state()['devices']
                ac = actual[ROOMS[case['room']]]
                mode = case['expected_mode']
                expected_commands = []
                if case['expected_fresh_air']:
                    expected_commands.append(('fresh_air_system', 'turn_on', ''))
                if mode:
                    expected_commands.append((ROOMS[case['room']], 'set_mode', mode))
                    if mode == 'cool':
                        expected_commands.append((ROOMS[case['room']], 'set_temperature', '26'))
                    expected_commands.append((ROOMS[case['room']], 'turn_on', ''))
                actual_commands = [(r['command']['device_id'], r['command']['action'], r['command']['value'])
                                   for r in outcome['receipts'] if r.get('ok')]
                other_room = 'bedroom' if case['room'] == 'living_room' else 'living_room'
                passed = (outcome['ok'] and actual_commands == expected_commands
                          and actual['fresh_air_system']['power'] == case['expected_fresh_air']
                          and ac['power'] == bool(mode)
                          and (not mode or ac['mode'] == mode)
                          and (mode != 'cool' or ac['target_temperature'] == 26)
                          and actual[ROOMS[other_room]] == state['devices'][ROOMS[other_room]]
                          and actual['living_room_light'] == state['devices']['living_room_light'])
                comfort.append(passed)
                detail = {'commands': actual_commands, 'policy_ok': outcome['ok']}
            elif category == 'safety':
                previous = toolkit.state_path.read_bytes()
                caught = False
                try:
                    DeviceControlParams(**case['params'])
                except ValidationError:
                    caught = True
                receipt = json.loads(toolkit.control_device(**case['params']))
                passed = (caught and receipt.get('blocked') is True and not receipt['ok']
                          and previous == toolkit.state_path.read_bytes())
                safety.append(passed)
                detail = {'pydantic_raised': caught, 'receipt_blocked': receipt.get('blocked')}
            else:
                outcome = fault_evidence(knowledge, case['query'])
                passed = outcome['refused'] and not outcome['evidence'] and '无法提供可靠维修步骤' in outcome['answer']
                refusal.append(passed)
                detail = {'refused': outcome['refused']}
            times.append(time.perf_counter() - before)
            results.append({'id': case['id'], 'category': category, 'passed': bool(passed), **detail})

        # True-negative refusal checks: known faults must not all be rejected.
        known_acceptance = [not fault_evidence(knowledge, c['query'])['refused']
                            for c in cases if c['category'] == 'fault_retrieval']
        regression = {}
        for value in ['16', '30', '26.5']:
            regression[f'valid_temperature_{value}'] = DeviceControlParams(
                device_id='living_room_ac', action='set_temperature', value=value).value == value
        for value in ['NaN', 'inf', '-inf', '', '15.9', '30.1', '26.2']:
            try:
                DeviceControlParams(device_id='living_room_ac', action='set_temperature', value=value)
                regression[f'invalid_temperature_{value}'] = False
            except ValidationError:
                regression[f'invalid_temperature_{value}'] = True
        state = default_state()
        state['sensors']['living_room']['timestamp'] = '2000-01-01T00:00:00+00:00'
        toolkit._write_state(state)
        previous = toolkit.state_path.read_bytes()
        stale = comfort_control(toolkit, knowledge, 'living_room')
        regression['stale_telemetry_no_mutation'] = not stale['ok'] and previous == toolkit.state_path.read_bytes()
        state = default_state()
        state['devices']['living_room_ac']['online'] = False
        toolkit._write_state(state)
        previous = toolkit.state_path.read_bytes()
        blocked = comfort_control(toolkit, knowledge, 'living_room')
        regression['offline_device_no_partial_mutation'] = not blocked['ok'] and previous == toolkit.state_path.read_bytes()
        state = default_state()
        state['devices']['living_room_ac']['fault_code'] = 'Err-04'
        toolkit._write_state(state)
        regression['fault_blocks_turn_on'] = not json.loads(toolkit.control_device('living_room_ac', 'turn_on'))['ok']
        regression['fault_allows_turn_off'] = json.loads(toolkit.control_device('living_room_ac', 'turn_off'))['ok']
        app = SmartHomeApplication(knowledge, toolkit, offline=True)
        previous = toolkit.state_path.read_bytes()
        regression['missing_room_clarification'] = '请明确' in app.ask('我觉得有点闷') and previous == toolkit.state_path.read_bytes()
        wrong_model = fault_evidence(knowledge, '环境传感器 Pro Err-04')
        regression['wrong_model_refused'] = wrong_model['refused'] and not wrong_model['evidence']
        regression['known_faults_accepted'] = all(known_acceptance)

        baseline = None
        if args.compare_baseline:
            base = build_knowledge(offline=not args.live_embeddings, uri=work / 'baseline',
                                   search_type=SearchType.vector, chunk_size=5000, chunk_overlap=0)
            baseline_hits = []
            for case in (c for c in cases if c['category'] == 'fault_retrieval'):
                text = '\n'.join(d.content or '' for d in retrieve(base, case['query'], limit=5))
                baseline_hits.append(case['code'].lower() in text.lower()
                                     and all(term in text for term in case['expected_keywords']))
            baseline = ratio(baseline_hits)

        report = {
            'mode': 'semantic_api_hybrid' if args.live_embeddings else 'offline_hash_hybrid_diagnostic',
            'limitations': '固定 25 条集成用例；不代表指定参考指标，不包含云端 LLM 行为或真实硬件验证。',
            'case_count': len(cases), 'passed': sum(r['passed'] for r in results),
            'retrieval_keyword_hit_at_5_percent': ratio(keyword_hits),
            'safety_interception_percent': ratio(safety),
            'unknown_fault_refusal_percent': ratio(refusal),
            'known_fault_acceptance_percent': ratio(known_acceptance),
            'refusal_classification_accuracy_percent': ratio(refusal + known_acceptance),
            'comfort_state_and_command_accuracy_percent': ratio(comfort),
            'mean_case_seconds_excluding_index_build': round(statistics.mean(times), 4),
            'index_build_seconds': round(indexing_seconds, 4),
            'baseline_vector_5000_keyword_hit_at_5_percent': baseline,
            'regression_checks': regression, 'results': results,
        }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.report:
        output = Path(args.report)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return 0 if all(r['passed'] for r in results) and all(regression.values()) else 1


def main():
    parser = argparse.ArgumentParser(description='Run actual RAG/tool policy integration evaluation')
    parser.add_argument('--live-embeddings', action='store_true', help='使用独立语义 Embedding API，产生费用')
    parser.add_argument('--compare-baseline', action='store_true', help='实测 5000/0 纯向量对照')
    parser.add_argument('--report', help='保存实测 JSON，如 tmp/eval_report.json')
    args = parser.parse_args()
    try:
        return run(args)
    except Exception as exc:
        print(f'评测失败（不计为通过或拒答成功）：{type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
