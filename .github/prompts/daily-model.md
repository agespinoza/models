You are generating today's daily model for this repository. The goal is a model that is genuinely
useful to anyone who finds it: it answers a real question using REAL PUBLIC data and can be reused
on the reader's own data. Everything you write (code, comments, docs, TOPICS.md) must be in English.

Inputs: TODAY and TOPIC are given at the top of this prompt. TOPIC is the modeling technique. If
TOPIC is empty, there are no pending ideas left: choose a new classic data-analysis or statistics
technique (lowercase hyphenated slug) that does not appear in the Done table of TOPICS.md.

Do exactly this:

1. Read README.md, TOPICS.md, and the existing models/ and docs/ files to learn the style.
2. Choose a real, practical question that this technique answers well in everyday life, business,
   science or public policy (for example: forecasting energy demand, spotting unusual
   earthquakes, comparing conversion rates, segmenting countries by development indicators).
3. Download a REAL public dataset for it with Python (`urllib`) and save a small snapshot to
   `data/TODAY-TOPIC.csv` (at most 300 KB, trimmed to the columns and rows needed). Requirements:
   - no API key, no login, no personal data, and a license that allows redistribution
     (public domain, CC0, CC-BY, open government data);
   - reliable sources such as USGS, NOAA, World Bank, Our World in Data, Eurostat, data.gov,
     Open-Meteo, Frankfurter (ECB exchange rates), UCI, or vega-datasets;
   - if a download fails or the data is unsuitable, pick another real dataset. Never use
     synthetic data.
4. Create `models/TODAY-TOPIC.py`: a single script using ONLY the Python standard library.
   - Module docstring starting with `Daily model TODAY: <Title> (pure Python, no dependencies).`
     that states the real question, the data source and how to run it.
   - Reusable core: small documented functions that take plain Python lists or dicts, so they can
     be imported and used on other data.
   - A `main()` with `argparse`: by default it reads the snapshot in `data/`; `--csv PATH` (plus
     any needed column options) runs it on the reader's own CSV.
   - Deterministic, finishes in under 10 seconds, prints a clear, human-readable answer to the
     question (not just raw numbers).
5. Run it with `python3 models/TODAY-TOPIC.py` and fix it until it works without errors.
6. Create `docs/TODAY-TOPIC.md` with these sections: Question, Who can use it (concrete real-world
   uses), Data (source name, URL, license, retrieval date, columns used, rows), Method, How to run
   it (default and with your own CSV), Output (the REAL output pasted), How to read the result,
   Limitations. Do not invent numbers.
7. Update TOPICS.md: add a row at the end of the Done table (Date, Topic, File, a summary of at most
   52 characters, the data source name, and the `[doc](docs/TODAY-TOPIC.md)` link) and remove the
   topic from "Pending ideas" if it is listed there.

Do not modify any other file and do not run git commands.
