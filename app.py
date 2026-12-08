"""Semantic Resume and Job Matching System."""

import io
import os

from flask import Flask, jsonify, render_template, request

from matcher.db import (
    add_job,
    add_resume,
    delete_job,
    delete_resume,
    get_job,
    get_resume,
    init_db,
    list_jobs,
    list_resumes,
    restore_samples,
)
from matcher.engine import rank_against
from matcher.parser import suggestions_for
from matcher.samples import JOBS, RESUMES

MAX_TEXT = 50000


def create_app(db_path=None):
    app = Flask(__name__)
    root = os.path.dirname(os.path.abspath(__file__))
    app.config["DB_PATH"] = db_path or os.path.join(root, "instance", "semantic.db")
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/samples")
    def samples():
        return jsonify({"resumes": RESUMES, "jobs": JOBS})

    @app.get("/api/resumes")
    def resumes():
        return jsonify(list_resumes())

    @app.get("/api/jobs")
    def jobs():
        return jsonify(list_jobs())

    @app.post("/api/resumes")
    def create_resume():
        payload = request.get_json(silent=True) or {}
        name = (payload.get("name") or "").strip()
        text = (payload.get("text") or "").strip()
        error = _validate_person(name, text, "a name")
        if error:
            return jsonify({"error": error}), 400
        return jsonify(add_resume(name, text)), 201

    @app.post("/api/jobs")
    def create_job():
        payload = request.get_json(silent=True) or {}
        title = (payload.get("title") or "").strip()
        company = (payload.get("company") or "").strip()
        text = (payload.get("text") or "").strip()
        error = _validate_person(title, text, "a job title")
        if error:
            return jsonify({"error": error}), 400
        if not company:
            return jsonify({"error": "Add a company name."}), 400
        if len(company) > 120:
            return jsonify({"error": "Company name is too long."}), 400
        return jsonify(add_job(title, company, text)), 201

    @app.delete("/api/resumes/<int:resume_id>")
    def remove_resume(resume_id):
        if not delete_resume(resume_id):
            return jsonify({"error": "Resume not found."}), 404
        return jsonify({"ok": True})

    @app.delete("/api/jobs/<int:job_id>")
    def remove_job(job_id):
        if not delete_job(job_id):
            return jsonify({"error": "Job not found."}), 404
        return jsonify({"ok": True})

    @app.post("/api/restore-samples")
    def restore():
        return jsonify(restore_samples())

    @app.post("/api/extract")
    def extract():
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            return jsonify({"error": "Choose a .txt, .md, .pdf, or .docx file."}), 400
        try:
            text = text_from_upload(upload)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        if not text.strip():
            return jsonify({"error": "No text could be read from that file."}), 422
        return jsonify({"text": text.strip()[:MAX_TEXT], "filename": upload.filename})

    @app.post("/api/analyze")
    def analyze():
        payload = request.get_json(silent=True) or {}
        resume_text = (payload.get("resume_text") or "").strip()
        if payload.get("resume_id"):
            stored = get_resume(payload.get("resume_id"))
            if stored is None:
                return jsonify({"error": "Resume not found."}), 404
            resume_text = stored["text"]
        if len(resume_text) < 20:
            return jsonify({"error": "Paste a resume with at least a few sentences."}), 400

        job_text = (payload.get("job_text") or "").strip()
        if job_text:
            documents = [
                {
                    "id": None,
                    "title": (payload.get("job_title") or "Pasted job description").strip(),
                    "company": (payload.get("company") or "").strip(),
                    "text": job_text,
                }
            ]
        else:
            documents = list_jobs()
            if not documents:
                return jsonify({"error": "Add a job in the library or paste a job description."}), 400

        profile, matches = rank_against(resume_text, documents, query_role="resume")
        missing = matches[0]["missing_skills"] if matches else []
        return jsonify(
            {
                "profile": profile,
                "suggestions": suggestions_for(profile, missing),
                "matches": matches,
            }
        )

    @app.post("/api/rank")
    def rank():
        payload = request.get_json(silent=True) or {}
        job_text = (payload.get("job_text") or "").strip()
        title = (payload.get("job_title") or "This role").strip()
        if payload.get("job_id"):
            stored = get_job(payload.get("job_id"))
            if stored is None:
                return jsonify({"error": "Job not found."}), 404
            job_text = stored["text"]
            title = stored["title"]
        if len(job_text) < 20:
            return jsonify({"error": "Paste a job description with at least a few sentences."}), 400
        resumes = list_resumes()
        if not resumes:
            return jsonify({"error": "Save at least one resume before ranking candidates."}), 400
        documents = [
            {
                "id": item["id"],
                "name": item["name"],
                "title": item["name"],
                "email": item["email"],
                "text": item["text"],
            }
            for item in resumes
        ]
        profile, matches = rank_against(job_text, documents, query_role="job")
        for match in matches:
            match["title"] = title
        return jsonify({"job_skills": profile["skill_labels"], "job_title": title, "candidates": matches})

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify({"error": "File is larger than 2 MB."}), 413

    return app


def _validate_person(name, text, name_label):
    if not name:
        return f"Add {name_label}."
    if len(name) > 120:
        return "That name is too long."
    if len(text) < 20:
        return "Add more text before saving."
    if len(text) > MAX_TEXT:
        return "Text is too long to store."
    return ""


def text_from_upload(upload):
    filename = upload.filename.lower()
    data = upload.read()
    if filename.endswith((".txt", ".md", ".csv")):
        return data.decode("utf-8", errors="ignore")
    if filename.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError("PDF support is unavailable. Paste the text instead.") from exc
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if filename.endswith(".docx"):
        try:
            from docx import Document
        except ImportError as exc:
            raise ValueError("Word support is unavailable. Paste the text instead.") from exc
        document = Document(io.BytesIO(data))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)
    raise ValueError("Use a .txt, .md, .pdf, or .docx file.")


app = create_app()


if __name__ == "__main__":
    with app.app_context():
        init_db()
    app.run(host="127.0.0.1", port=5055, debug=False)
