from conftest import ScriptedLLM
from support_rag.classify import classify
from support_rag.workflow import SupportWorkflow

VPN = "My VPN certificate expired, what do I do?"


def test_grounded_answer_is_returned_with_its_citation(store, embed):
    llm = ScriptedLLM("Renew the certificate from the self-service portal [kb-vpn].")
    res = SupportWorkflow(store, embed, llm, k=2).handle(VPN)
    assert not res.escalated and res.category == "access" and res.cited_doc_ids == ["kb-vpn"]
    assert "[kb-vpn] # VPN certificate expired" in llm.answer_prompts[0]  # the source reached the model


def test_billing_goes_to_a_human_without_retrieval_or_generation(store, embed):
    llm = ScriptedLLM("should never be used", label="billing")
    res = SupportWorkflow(store, embed, llm).handle("Why was my invoice charged twice?")
    assert res.escalated and res.reason == "policy:billing" and llm.answer_prompts == []


def test_billing_keywords_override_a_wrong_model_label(store, embed):
    res = SupportWorkflow(store, embed, ScriptedLLM("x", label="access")).handle("I need a refund for a double payment")
    assert res.reason == "policy:billing"


def test_weak_retrieval_escalates_before_the_model_is_asked(store, embed):
    llm = ScriptedLLM("made up answer [kb-vpn]", label="other")
    res = SupportWorkflow(store, embed, llm).handle("Can I bring my dog to the office?")
    assert res.escalated and res.reason == "weak_retrieval" and llm.answer_prompts == []


def test_answer_without_citation_is_not_sent_to_the_customer(store, embed):
    res = SupportWorkflow(store, embed, ScriptedLLM("Just restart it.")).handle(VPN)
    assert res.escalated and res.reason == "no_citation"


def test_citation_of_a_source_that_was_not_retrieved_escalates(store, embed):
    res = SupportWorkflow(store, embed, ScriptedLLM("Renew it [kb-made-up]."), k=2).handle(VPN)
    assert res.escalated and res.reason == "ungrounded_citation"


def test_model_decline_escalates(store, embed):
    res = SupportWorkflow(store, embed, ScriptedLLM("ESCALATE")).handle(VPN)
    assert res.escalated and res.reason == "model_declined"


def test_model_outage_becomes_an_escalation_not_an_exception(store, embed):
    res = SupportWorkflow(store, embed, ScriptedLLM(TimeoutError("model timed out"))).handle(VPN)
    assert res.escalated and res.reason == "llm_error:TimeoutError"


def test_store_outage_becomes_an_escalation(embed):
    class DownStore:
        def search(self, query, k):
            raise ConnectionError("db down")

    res = SupportWorkflow(DownStore(), embed, ScriptedLLM("x")).handle(VPN)
    assert res.escalated and res.reason == "retrieval_error:ConnectionError"


def test_unknown_model_label_falls_back_to_rules():
    assert classify("The printer is offline", lambda _: "Probably a hardware thing?") == "hardware"
    assert classify("Something else entirely", lambda _: "banana") == "other"
