You are generating today's daily model for this repository. Everything you write (code, comments,
docs, TOPICS.md) must be in English.

Inputs: TOPIC and TODAY are given at the top of this prompt. If TOPIC is empty, there are no pending
ideas left: choose a new classic data-analysis or statistics topic (lowercase hyphenated slug) that
does not appear in the Done table of TOPICS.md.

Do exactly this:

1. Read README.md, TOPICS.md, one existing script in models/ and one existing doc in docs/ to
   learn the style.
2. Create `models/TODAY-TOPIC.py`: a single self-contained script using ONLY the Python standard
   library, deterministic (`random.seed`), with a small synthetic dataset, a module docstring that
   starts with `Daily model TODAY: <Title> (pure Python, no dependencies).` and explains the idea,
   the dataset and how to run it. It must finish in under 10 seconds and print a short readable
   result.
3. Run it with `python3 models/TODAY-TOPIC.py` and fix it until it runs without errors.
4. Create `docs/TODAY-TOPIC.md` following the structure of the existing docs (Problem, Idea, Data,
   Method, Output, Takeaways, Limitations). Paste the REAL output of the script and write takeaways
   that match it; do not invent numbers.
5. Update TOPICS.md: add a row at the end of the Done table (Date, Topic, File, a summary of at
   most 52 characters, and the `[doc](docs/TODAY-TOPIC.md)` link) and remove the topic from
   "Pending ideas" if it is listed there.

Do not modify any other file and do not run git commands.
