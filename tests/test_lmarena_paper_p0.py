"""Semantic and leakage regressions for the paper-v1 preparation boundary."""
from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
import pytest

from benchmarks.lmarena_paper.contracts import JudgeTask, VisibleRequest, paired_quality_bounds, validate_judgment
from benchmarks.lmarena_paper.data import build, recover, source_groups, verify
from benchmarks.lmarena_paper.freeze import sha256


def message(role, text, *, image=False):
    content = [{'type': 'text', 'text': text}]
    if image:
        content.append({'type': 'image', 'text': None})
    return {'role': role, 'content': content}


def test_recover_selected_side_prefix_has_no_target_answer():
    conversation = [message('user', 'Remember 7'), message('assistant', 'OK'),
                    message('user', 'What number?'), message('assistant', '7')]
    result = recover(conversation, 'What number?', '7')
    assert result['exclusion_reason'] is None
    assert result['prefix_needed'] and result['prefix_recovered']
    assert json.loads(result['context_json']) == [
        {'role': 'user', 'content': 'Remember 7'}, {'role': 'assistant', 'content': 'OK'}]
    assert result['target_user_index'] == 2


@pytest.mark.parametrize('conversation,reason', [
    ([message('user', 'q', image=True), message('assistant', 'a')], 'unsupported_target_content'),
    ([message('user', 'q'), message('assistant', 'a', image=True)], 'unsupported_reference_content'),
    ([message('user', 'old', image=True), message('assistant', 'OK'), message('user', 'q'),
      message('assistant', 'a')], 'unavailable_context'),
    ([message('user', 'q'), message('assistant', 'wrong')], 'source_mapping_error'),
    ([message('user', 'q'), message('assistant', 'a'), message('user', 'future')], 'malformed_conversation'),
    (None, 'unavailable_context'),
])
def test_recover_exclusions(conversation, reason):
    assert recover(conversation, 'q', 'a')['exclusion_reason'] == reason


def test_unselected_rows_bridge_source_groups():
    rows = [
        {'id': 'a', 'evaluation_session_id': 's1', 'question': 'selected one'},
        {'id': 'b', 'evaluation_session_id': 's1', 'question': ' ＤＵＰ '},
        {'id': 'c', 'evaluation_session_id': 's2', 'question': 'dup'},
        {'id': 'd', 'evaluation_session_id': 's2', 'question': 'selected two'},
        {'id': 'e', 'evaluation_session_id': 's3', 'question': 'unrelated'}]
    groups = source_groups(rows)
    assert len(set(groups[:4])) == 1
    assert groups[4] != groups[0]


def test_judgment_identity_and_paired_unresolved():
    task = JudgeTask('question', '[]', 'unknown', 'assistant', 'answer')
    assert task.task_id == JudgeTask('question', '[ ]', 'unknown', 'assistant', 'answer').task_id
    assert task.task_id != JudgeTask('question', '[]', 'unknown', 'assistant', 'different').task_id
    assert paired_quality_bounds(task.task_id, task.task_id, 'unresolved', 'unresolved') == (0, 0)
    assert paired_quality_bounds('a', 'b', 'unresolved', 'unresolved') == (-1, 1)
    with pytest.raises(ValueError):
        paired_quality_bounds('a', 'b', 'NOT_SCORED', 'valid')
    with pytest.raises(ValueError):
        paired_quality_bounds('a', 'a', 'valid', 'invalid')
    value = {'verdict': 'unresolved', 'reason': 'insufficient_evidence', 'rationale': 'No dated source', 'evidence': []}
    assert validate_judgment(value) == value
    with pytest.raises(ValueError):
        validate_judgment({**value, 'method': 'attrsc'})
    with pytest.raises(ValueError):
        validate_judgment({**value, 'verdict': 'equivalent'})


def test_public_request_drops_source_and_evaluation_metadata():
    private = {'query_id': 1, 'query': 'q', 'context_json': '[]', 'temporal_reference': 'unknown',
               'application_scope': 'assistant', 'source_winner': 'both_bad', 'split': 'test',
               'answer': 'private reference', 'offline_verdict': 'invalid', 'source_group_id': 'secret'}
    visible = VisibleRequest.from_private_row(private)
    assert set(vars(visible)) == {'query_id', 'query', 'context_json', 'temporal_reference', 'application_scope'}


def test_real_preparation_and_tamper_detection(tmp_path, monkeypatch):
    # Small authentic source layout; a both_bad answer remains eligible.
    raw_dir = tmp_path / 'data/lmarena_arena_human_preference_140k/data'
    qa_dir = tmp_path / 'data/lmarena_arena_human_preference_140k_qa'
    query_dir = tmp_path / 'data/AnswerReuse-Arena'
    for p in [raw_dir, qa_dir, query_dir]:
        p.mkdir(parents=True)
    raw, qa, queries = [], [], []
    for i in range(6):
        question, answer = f'question {i}', 'a' * (2048 if i == 0 else 2)
        conversation = [message('user', 'previous'), message('assistant', 'earlier'),
                        message('user', question, image=i == 5), message('assistant', answer)]
        raw.append({'id': str(i), 'evaluation_session_id': f's{i}', 'model_a': 'real-a',
                    'model_b': 'real-b', 'winner': 'both_bad', 'conversation_a': conversation,
                    'conversation_b': [message('user', question), message('assistant', 'other answer')]})
        qa.append({'id': str(i), 'evaluation_session_id': f's{i}', 'selected_side': 'a',
                   'selected_model': 'real-a', 'winner': 'both_bad', 'quality': 'bad',
                   'question': question, 'answer': answer, 'timestamp': None})
        queries.append({'id': i, 'source_row_id': i, 'prompt': question,
                        'response_gpt-4.1-nano': answer, 'semantic_neighbor_count': 0})
    table = pa.Table.from_pylist(raw)
    for i in range(7):
        pq.write_table(table if i == 0 else table.slice(0, 0), raw_dir / f'{i}.parquet')
    pq.write_table(pa.Table.from_pylist(qa), qa_dir / 'train.parquet')
    pq.write_table(pa.Table.from_pylist(queries), query_dir / 'train.parquet')
    (query_dir / 'dataset_manifest.json').write_text(json.dumps({
        'source_sha256': sha256(qa_dir / 'train.parquet'),
        'outputs': {'queries': {'sha256': sha256(query_dir / 'train.parquet')}}}))
    repo = Path(__file__).resolve().parents[1]
    config = json.loads((repo / 'configs/attrsc_lmarena_paper_v1.json').read_text())
    config['data']['selected_count'] = 6
    config['representations']['dimensions'] = 2
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(config))
    tokenizer_dir = tmp_path / 'tokenizer'
    tokenizer_dir.mkdir()
    (tokenizer_dir / 'tokenizer.json').write_text('{}')
    embedding_dir = tmp_path / 'embeddings'
    embedding_dir.mkdir()
    (embedding_dir / 'texts.json').write_text(json.dumps([q['prompt'] for q in queries]))
    np.save(embedding_dir / 'vectors.npy', np.tile(np.array([[1, 0]], dtype=np.float32), (6, 1)), allow_pickle=False)
    (embedding_dir / 'manifest.json').write_text(json.dumps({
        'embedding': {'model': 'qwen3-embedding:8b'},
        'texts_sha256': sha256(embedding_dir / 'texts.json'),
        'vectors_sha256': sha256(embedding_dir / 'vectors.npy')}))

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return list(range(sum(len(m['content']) for m in messages) + 10))

        def encode(self, text, **kwargs):
            return list(range(len(text)))

    monkeypatch.setattr('transformers.AutoTokenizer.from_pretrained', lambda *a, **k: Tokenizer())
    bundle = tmp_path / 'frozen'
    result = build(tmp_path, bundle, config_path, tokenizer_dir, embedding_dir)
    assert result['verified'] and result['eligible'] == 5
    assert result['requests_by_split'] == {'calibration': 1, 'test': 4}
    audit = json.loads((bundle / 'input_audit.json').read_text())
    assert audit['eligible_both_bad'] == 5 and audit['eligible_zero_neighbor'] == 5
    assert audit['reference_not_scored'] == 5 and audit['reference_unresolved'] is None
    tokens = pq.read_table(bundle / 'baseline_tokens.parquet').to_pylist()
    assert tokens[0]['output_tokens'] == 2048  # Complete answer, no historical cap.
    assert tokens[0]['input_tokens'] > len('question 0') + 10
    renamed = query_dir.with_name('renamed-benchmark')
    query_dir.rename(renamed)
    query_dir.symlink_to(renamed.name, target_is_directory=True)
    assert verify(bundle)['verified']
    with pytest.raises(FileExistsError):
        build(tmp_path, bundle, config_path, tokenizer_dir, embedding_dir)
    (bundle / 'orders/test_seed_42.json').write_text('{}')
    with pytest.raises(ValueError, match='hash mismatch'):
        verify(bundle)
