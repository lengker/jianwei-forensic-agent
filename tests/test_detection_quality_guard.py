"""Regression cases for false-positive control, mode isolation and degraded inference."""
from types import SimpleNamespace
import numpy as np
import pytest
from schemas.forensic_result import ToolResult, Modality
from services.orchestrator.evidence_fusion import fuse
from services.reasoning import llm_client

def tool(name, score, backend='native'):
    return ToolResult(tool=name,modality=Modality.IMAGE,status='ok',fake_score=score,
                      localization_score=score,reliability_score=.9,backend=backend)

def test_local_edit_negatives_cannot_refute_generation():
    generated=[tool('effort',1),tool('npr',1),tool('univfd',1)]
    plain=fuse(generated,analysis_mode='aigc')
    mixed=fuse(generated+[tool('trufor',0),tool('mvssnet',0)],analysis_mode='aigc')
    assert mixed.authenticity_score==plain.authenticity_score
    assert mixed.n_usable==3
    assert mixed.n_planned==3
    assert mixed.verdict=='manipulated'
    assert all(c['feature_only'] for c in mixed.weighted_contributions if c['tool'] in {'trufor','mvssnet'})

def test_single_aigc_outlier_requires_review():
    result=fuse([tool('effort',1),tool('npr',0),tool('univfd',0)],analysis_mode='aigc')
    assert result.verdict=='inconclusive'
    assert '相互印证' in result.inconclusive_reason


def test_ambiguous_aigc_job_does_not_schedule_edit_detectors(monkeypatch):
    from services.orchestrator import forensic_agent
    from services.orchestrator.planner import AnalysisPlan

    agent = SimpleNamespace(media=SimpleNamespace(extra={"analysis_mode": "aigc"}))
    plan = AnalysisPlan(Modality.IMAGE, ["effort", "spec_clip"], [])
    results = [tool("effort", 0.25), tool("spec_clip", 0.75)]
    assert forensic_agent.policy.should_run_secondary(results)
    assert "mvssnet" in forensic_agent.secondary_plan(plan, [0.25, 0.75])

    def unexpected_run(*args, **kwargs):
        pytest.fail("The AIGC job scheduled secondary edit detectors")

    monkeypatch.setattr(forensic_agent, "run_operators", unexpected_run)
    assert forensic_agent.ForensicAgent._secondary_validation(agent, plan, {}, results) is results

def test_heuristic_surrogates_cannot_claim_native_validation():
    result=fuse([tool('effort',1,'heuristic'),tool('npr',1,'heuristic')],analysis_mode='aigc')
    assert result.verdict=='inconclusive'
    assert result.n_usable==0
    assert len(result.missing_tools)==2

@pytest.mark.parametrize('module,cls',[('effort_adapter','EffortAdapter'),('npr_adapter','NPRAdapter'),('univfd_adapter','UnivFDAdapter')])
def test_native_failure_is_labelled_and_next_call_recovers(monkeypatch,module,cls):
    import importlib
    cls=getattr(importlib.import_module('services.image_forensics.'+module),cls)
    spec=SimpleNamespace(backend='native',options={'device':'cpu'})
    adapter=cls(spec);adapter._loaded_backend='native';adapter._model=object()
    def fail(*a,**k):raise RuntimeError('transient')
    monkeypatch.setattr(adapter,'_predict_native',fail)
    result=adapter.run({'image':np.zeros((32,32,3),dtype=np.uint8)})
    assert result.backend=='heuristic'
    assert adapter.backend=='native'
    monkeypatch.setattr(adapter,'_predict_native',lambda *a,**k:{'fake_score':.1,'reliability_score':.9})
    assert adapter.run({'image':np.zeros((32,32,3),dtype=np.uint8)}).backend=='native'

def test_project_key_beats_unrelated_environment_key(monkeypatch):
    import dotenv
    monkeypatch.delenv('LLM_API_KEY',raising=False)
    monkeypatch.setenv('OPENAI_API_KEY','unrelated-host-key')
    monkeypatch.setattr(dotenv,'dotenv_values',lambda *a,**k:{'LLM_API_KEY':'project-key','LLM_BASE_URL':'https://example.invalid/v1'})
    assert llm_client.api_key()=='project-key'
    monkeypatch.setenv('LLM_API_KEY','explicit-override')
    assert llm_client.api_key()=='explicit-override'

def test_endpoint_and_model_read_project_file(monkeypatch):
    import dotenv
    for k in ['LLM_BASE_URL','LLM_MODEL']:monkeypatch.delenv(k,raising=False)
    monkeypatch.setattr(dotenv,'dotenv_values',lambda *a,**k:{'LLM_BASE_URL':'https://example.invalid/v1','LLM_MODEL':'test-model'})
    assert llm_client.reasoning_config()['base_url']=='https://example.invalid/v1'
    assert llm_client.reasoning_config()['model']=='test-model'
