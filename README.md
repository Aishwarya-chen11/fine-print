# Fine Print

Ask a plain-English question about Canadian banking or privacy law, and get an answer that shows exactly where the law says so. If it can't find one, it says "I don't know".

> **Status:** search, agent, tests and web page are built. The AI steps have had a dry run with Claude Haiku, but haven't been run through the API yet.

## The interesting bits

**It follows cross-references.** The Bank Act says a bank must deal with your complaint within "the prescribed period". A separate regulation says that period is 56 days. Neither passage is a full answer, so Fine Print links the two and fetches both.

**It can't fake a quote.** Every claim must come with a word-for-word quote. Plain code, not AI, checks that the quote really is in the passage it cites. If it isn't, the claim is thrown away.

**It speaks both languages.** People say "gift card". The law says "prepaid payment product". Claude translates the question into legal wording before searching.

```
translate -> search -> answer -> check quotes -> done
    ^                                |
    '-------- try once more ---------'
```

## How good is it?

### Finding the right law

"All evidence" means every passage needed for a full answer was in the top 8. The 16 fresh questions were written after the AI's instructions were final, to check that the gains weren't just tuning.

| Search | 40 original questions | 16 fresh questions |
|---|---|---|
| Your words only | 62% | 69% |
| **Your words + Claude's legal translation** | **88%** | **88%** |

Without any AI, on the 40 original questions:

| Search method | All evidence | Two-part questions (6) | Right passage first |
|---|---|---|---|
| Keywords only (BM25) | 52% | 33% | 25% |
| Meaning only (embeddings) | 57% | 33% | 32% |
| Both together | 60% | 50% | 30% |
| **Both + cross-references** | **62%** | **67%** | **30%** |

### Answering

From the dry run on all 56 questions, one try each:

| What happened | Questions |
|---|---|
| Answered, citing a passage marked correct | 47 of 56 |
| Answered from other passages only | 2 of 56 |
| Said "I don't know" when an answer existed | 7 of 56 |
| Refused a trick question ("What's the weather in Toronto?") | 12 of 12 |

The quote check read 91 claims and dropped one: the quote had quietly lost a few words from the middle. Every answer is in `eval/dry-run.json`.

### What to keep in mind

- **How the dry run worked:** a separate Claude Haiku helper ran both AI steps in batches, seeing only the instructions, questions and passages. The live app asks one question at a time and gets a second try, so its scores may differ.
- **The set is small.** On the 40 questions, one question is worth 2.5 points.
- **"Cites a correct passage" isn't the same as "correct".** It's a check on sources, not a legal review.
- **The first version of the test was wrong once.** It said $1,500 of a cheque must be available right away. The model answered $100, and on a second read of the law, the model had it right. The $1,500 figure is about how long a cheque can be held.
- I limited the Bank Act to its consumer part and improved the AI's instructions once, after seeing early results on the original 40.

## Run it

```bash
pip install -r requirements-dev.txt
python -m pytest -q          # tests, no key needed
python -m eval.run           # the table above, no key needed
uvicorn fine_print.api:app   # http://localhost:8000
```

Without a key it runs in search-only mode. To switch on answers, set `ANTHROPIC_API_KEY` in your terminal, never in a file you commit. Then score them with `python -m eval.answers --limit 5`.

| Setting | Default | What it does |
|---|---|---|
| `FINE_PRINT_MODEL` | `claude-haiku-5-5` | Which Claude model to use |
| `FINE_PRINT_PER_MINUTE` | 10 | Questions per visitor per minute |
| `FINE_PRINT_PER_DAY` | 300 | Total questions per day, to cap the cost |

## What's inside

| File | Job |
|---|---|
| `fine_print/corpus.py` | Turns Justice Canada's XML into passages you can cite |
| `fine_print/retrieve.py` | Keyword search, embeddings and cross-references |
| `fine_print/agent.py` | The LangGraph agent and the quote check |
| `fine_print/api.py` | FastAPI app, usage limits and the web page |
| `eval/` | Test questions and scoring |

## Limits

- It covers five federal laws and regulations, in English. It doesn't cover provincial law, tax or investments.
- The quote check proves that the words are real. It can't prove that the plain-English summary is a fair reading of them.
- This is a learning project, not legal advice.

Law text: [Justice Canada](https://github.com/justicecanada/laws-lois-xml), under the [Open Government Licence - Canada](https://open.canada.ca/en/open-government-licence-canada), copied December 2026. It isn't the official version.
