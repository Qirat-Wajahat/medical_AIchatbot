# Testing

## Test framework and command

`test_chatbot.py` uses Python's built-in `unittest` framework and the Flask test client. From the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
$env:GROQ_LLM_ENABLED = '0'
python test_chatbot.py
```

The current suite contains 48 tests. In the audited environment it completed in 4.578 seconds with all tests passing.

## Coverage groups

| Area | Examples of behavior verified |
|---|---|
| Symptom understanding | Alias recognition, uncertain and negated symptoms, duration, symptom ordering, food context, and later corrections. |
| Safety handling | Emergency priority, suspected emergency clarification, overdose phrases, and no product cards when emergency handling takes priority. |
| Follow-up context | Follow-up selection, skipping known symptoms, avoiding repeated questions, and retaining symptom status across multiple turns. |
| Catalogue retrieval | Symptom-token matches, product-image requirements, antibiotic filtering, no accidental nasal/chest-congestion match, and no duplicate cards in a session. |
| Recorded product usage | Product identity resolution, missing or ambiguous usage, formulation/strength separation, and verbatim catalogue text. |
| Groq integration | Mocked API response, disabled mode, timeout fallback, unsafe generated reply rejection, and context handoff. These tests do not call the live Groq service. |
| Web flow and sessions | Greeting route, frontend card output, GET/POST behavior, and separate browser-session histories. |

## Interpreting the results

The suite checks application behavior and safety-oriented response shaping. It is not a clinical validation set, a measure of diagnostic accuracy, a concurrency test, or a load test. Groq is mocked in integration tests; successful tests do not establish live API availability or latency.

## Regression checks for future concurrency work

After changing WSGI worker configuration or application execution:

1. Run the complete test suite with Groq disabled.
2. Repeat tests for session isolation, later symptom correction, emergency priority, and catalogue usage.
3. Run a fixed concurrent-client workload with independent cookies and inspect HTTP failures as well as output behavior.
4. Confirm deterministic emergency text and product/usage content remain application-controlled.
5. If testing live Groq, keep that experiment separate and use only synthetic, non-sensitive prompts.

## Known gaps

- No pytest configuration or separate unit/integration test directories are present.
- No committed load/performance benchmark runner is present.
- The live Groq endpoint is not exercised by the test suite.
- No clinical correctness or medical safety study is provided by these software tests.
