# Semantic Resume and Job Matching System

Local web app that scores resumes against job descriptions and ranks a candidate library against a role.

Matching uses two signals:

- **Semantic similarity:** TF-IDF cosine similarity over unigrams and bigrams, after aliases are rewritten to one canonical skill (`Node.js` and `NodeJS`, `Postgres` and `PostgreSQL`, `Amazon Web Services` and `AWS`).
- **Skill coverage:** the share of skills detected in the job that also appear in the resume.

Overall fit is 62% semantic similarity and 38% skill coverage. If a job has no recognizable skills, the score is semantic only.

## Run

```powershell
python -m unittest tests.test_matcher -v
python app.py
```

Open http://127.0.0.1:5055

The library starts with six resumes and six jobs. Paste your own text, or upload `.txt`, `.md`, `.pdf`, or `.docx`.

## What you can do

- Match one resume to every saved job, or to a single pasted description.
- Rank every saved resume against a job.
- Save, reuse, and delete resumes and jobs.
- Restore the sample library if you delete it.
