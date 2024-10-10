from conftest import ScriptedLLM
from support_rag.classify import classify
from support_rag.workflow import SupportWorkflow

VPN = "My VPN certificate expired, what do I do?"


def test_grounded_answer_is_returned_with_its_citation(store, embed):
    llm = ScriptedLLM("Renew the certificate from the self-service portal [kb-vpn].")
    res = SupportWorkflow(store, embed, llm, k=2).handle(VPN)
    assert not res.escalated and res.category == "access" and res.cited_doc_ids == ["kb-vpn"]
    assert "[kb-vpn] # VPN certificate expired" in llm.answer_prompts[0]  # the source reached the model
