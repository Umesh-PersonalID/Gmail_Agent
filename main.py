"""Gmail agent that plans a search from a natural-language query, fetches
matching mail, and prints the most relevant results.

Required setup:
- Set OPENAI_API_KEY in your environment.
- Create a Google OAuth client file named credentials.json next to this script.
- Install dependencies:
  pip install google-api-python-client google-auth-httplib2 google-auth-oauthlib
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import re
import textwrap
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from importlib import import_module
from pathlib import Path
from typing import Any, Dict, List


SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
BASE_DIR = Path(__file__).resolve().parent
TOKEN_PATH = BASE_DIR / "token.json"
DEFAULT_CREDENTIALS_PATH = BASE_DIR / "credentials.json"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")


@dataclass
class GmailMessage:
	message_id: str
	thread_id: str
	subject: str
	sender: str
	date: str
	snippet: str
	body: str
	label_ids: List[str]


def load_google_modules():
	"""Import Gmail client libraries only when the Gmail flow actually runs."""

	try:
		request_module = import_module("google.auth.transport.requests")
		credentials_module = import_module("google.oauth2.credentials")
		flow_module = import_module("google_auth_oauthlib.flow")
		discovery_module = import_module("googleapiclient.discovery")
	except ModuleNotFoundError as error:
		raise RuntimeError(
			"Missing Google Gmail dependencies. Install google-api-python-client, "
			"google-auth-httplib2, and google-auth-oauthlib."
		) from error

	return {
		"Request": request_module.Request,
		"Credentials": credentials_module.Credentials,
		"InstalledAppFlow": flow_module.InstalledAppFlow,
		"build": discovery_module.build,
	}


def resolve_credentials_path() -> Path:
	"""Return the Google OAuth client file path to use for Gmail access."""

	configured_path = os.getenv("GMAIL_CREDENTIALS_FILE") or os.getenv("GOOGLE_OAUTH_CLIENT_FILE")
	if configured_path:
		return Path(configured_path).expanduser().resolve()
	return DEFAULT_CREDENTIALS_PATH
  

def oauth_setup_message(credentials_path: Path) -> str:
	return textwrap.dedent(
		f"""
		Gmail access needs a Google OAuth client file, separate from OPENAI_API_KEY.

		Expected file:
		- {credentials_path}

		Set it via one of these environment variables if you want to use a different path:
		- GMAIL_CREDENTIALS_FILE
		- GOOGLE_OAUTH_CLIENT_FILE

		Then create OAuth client credentials in Google Cloud Console, download the JSON file,
		and save it at that path. After the first sign-in, a token.json cache will be created.
		"""
	).strip()


def load_gmail_service():
	"""Authenticate with Gmail using the local OAuth token cache."""

	google_modules = load_google_modules()
	Request = google_modules["Request"]
	Credentials = google_modules["Credentials"]
	InstalledAppFlow = google_modules["InstalledAppFlow"]
	build = google_modules["build"]
	credentials_path = resolve_credentials_path()

	credentials = None

	if TOKEN_PATH.exists():
		credentials = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)

	if not credentials or not credentials.valid:
		if credentials and credentials.expired and credentials.refresh_token:
			credentials.refresh(Request())
		else:
			if not credentials_path.exists():
				raise FileNotFoundError(oauth_setup_message(credentials_path))
			flow = InstalledAppFlow.from_client_secrets_file(str(credentials_path), SCOPES)
			credentials = flow.run_local_server(port=0)

		TOKEN_PATH.write_text(credentials.to_json(), encoding="utf-8")

	return build("gmail", "v1", credentials=credentials)


def call_openai_json(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
	"""Call OpenAI and expect a JSON object back."""

	api_key = os.getenv("OPENAI_API_KEY")
	if not api_key:
		raise EnvironmentError("OPENAI_API_KEY is not set")

	payload = {
		"model": OPENAI_MODEL,
		"messages": [
			{"role": "system", "content": system_prompt},
			{"role": "user", "content": user_prompt},
		],
		"temperature": 0,
		"response_format": {"type": "json_object"},
	}

	request = urllib.request.Request(
		"https://api.openai.com/v1/chat/completions",
		data=json.dumps(payload).encode("utf-8"),
		headers={
			"Authorization": f"Bearer {api_key}",
			"Content-Type": "application/json",
		},
		method="POST",
	)

	try:
		with urllib.request.urlopen(request, timeout=60) as response:
			raw = response.read().decode("utf-8")
	except urllib.error.HTTPError as error:
		message = error.read().decode("utf-8", errors="ignore")
		raise RuntimeError(f"OpenAI request failed: {message}") from error

	data = json.loads(raw)
	content = data["choices"][0]["message"]["content"]
	return json.loads(content)


def build_query_plan(user_query: str) -> Dict[str, Any]:
	"""Turn the user question into a Gmail search plan."""

	current_date = datetime.now().strftime("%Y-%m-%d")
	system_prompt = textwrap.dedent(
		"""
		You convert natural-language questions into concise Gmail search plans.
		Return valid JSON only with these keys:
		- gmail_query: a Gmail search string using operators like from, to, subject,
		  newer_than, older_than, after, before, has:attachment, label, OR, and quotes.
		- max_results: integer from 1 to 20.
		- focus: short string explaining what to look for.
		- keywords: array of important terms.
		If the user asks something broad, make the query broad but still useful.
		"""
	).strip()
 
	user_prompt = textwrap.dedent(
		f"""
		Current date: {current_date}
		User query: {user_query}
		"""
	).strip()

	try:
		plan = call_openai_json(system_prompt, user_prompt)
	except Exception:
		plan = {}

	local_plan = heuristic_query_plan(user_query)
	if not isinstance(plan, dict):
		plan = {}

	plan = {**local_plan, **plan}

	gmail_query = str(plan.get("gmail_query") or fallback_gmail_query(user_query)).strip()
	max_results = plan.get("max_results") or 10

	try:
		max_results = max(1, min(int(max_results), 20))
	except (TypeError, ValueError):
		max_results = 10

	return {
		"gmail_query": gmail_query,
		"max_results": max_results,
		"focus": str(plan.get("focus") or "relevant emails"),
		"keywords": plan.get("keywords") or [],
	}


def heuristic_query_plan(user_query: str) -> Dict[str, Any]:
	"""Create a usable Gmail query even when OpenAI is unavailable."""

	lowered = user_query.lower()
	tokens = re.findall(r"[a-z0-9@._-]+", lowered)

	if any(word in lowered for word in ["first", "one email", "single email", "top email"]):
		return {
			"gmail_query": "in:anywhere",
			"max_results": 1,
			"focus": "the first matching email",
			"keywords": tokens,
		}

	if any(word in lowered for word in ["latest", "recent", "newest", "last"]):
		return {
			"gmail_query": "in:anywhere newer_than:90d",
			"max_results": 5,
			"focus": "recent matching emails",
			"keywords": tokens,
		}

	if re.search(r"\b(from|sender|sent by)\b", lowered):
		return {
			"gmail_query": fallback_gmail_query(user_query),
			"max_results": 10,
			"focus": "emails from the requested sender",
			"keywords": tokens,
		}

	if re.search(r"\b(subject|about|regarding)\b", lowered):
		return {
			"gmail_query": fallback_gmail_query(user_query),
			"max_results": 10,
			"focus": "emails about the requested topic",
			"keywords": tokens,
		}

	return {
		"gmail_query": fallback_gmail_query(user_query),
		"max_results": 10,
		"focus": "relevant emails",
		"keywords": tokens,
	}


def fallback_gmail_query(user_query: str) -> str:
	"""Basic keyword fallback when the planner cannot call OpenAI."""

	phrase_matches = re.findall(r'"([^"]+)"', user_query)
	words = re.findall(r"[A-Za-z0-9@._-]{3,}", user_query)
	query_parts = phrase_matches + words[:8]
	if not query_parts:
		return "in:anywhere"
	return " ".join(query_parts)


def decode_base64url(value: str) -> str:
	padding = "=" * (-len(value) % 4)
	return base64.urlsafe_b64decode(value + padding).decode("utf-8", errors="ignore")


def strip_html(value: str) -> str:
	value = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", value)
	value = re.sub(r"(?s)<[^>]+>", " ", value)
	value = re.sub(r"&nbsp;", " ", value)
	value = re.sub(r"&amp;", "&", value)
	value = re.sub(r"&lt;", "<", value)
	value = re.sub(r"&gt;", ">", value)
	value = re.sub(r"\s+", " ", value)
	return value.strip()


def extract_text_from_payload(payload: Dict[str, Any]) -> str:
	"""Recursively pull the best text body from a Gmail message payload."""

	if not payload:
		return ""

	mime_type = payload.get("mimeType", "")
	body = payload.get("body", {})
	data = body.get("data")

	if payload.get("parts"):
		plain_parts: List[str] = []
		html_parts: List[str] = []
		for part in payload["parts"]:
			text = extract_text_from_payload(part)
			if not text:
				continue
			part_mime = part.get("mimeType", "")
			if part_mime == "text/html":
				html_parts.append(text)
			else:
				plain_parts.append(text)
		if plain_parts:
			return "\n".join(plain_parts).strip()
		if html_parts:
			return "\n".join(html_parts).strip()
		return ""

	if not data:
		return ""

	decoded = decode_base64url(data)
	if mime_type == "text/html":
		return strip_html(decoded)
	return decoded.strip()


def get_header(headers: List[Dict[str, str]], name: str) -> str:
	for header in headers or []:
		if header.get("name", "").lower() == name.lower():
			return header.get("value", "")
	return ""


def fetch_messages(service, gmail_query: str, max_results: int) -> List[GmailMessage]:
	response = (
		service.users()
		.messages()
		.list(userId="me", q=gmail_query, maxResults=max_results)
		.execute()
	)

	messages = []
	for item in response.get("messages", []):
		full_message = (
			service.users()
			.messages()
			.get(userId="me", id=item["id"], format="full")
			.execute()
		)

		payload = full_message.get("payload", {})
		headers = payload.get("headers", [])
		subject = get_header(headers, "Subject")
		sender = get_header(headers, "From")
		date = get_header(headers, "Date")
		body = extract_text_from_payload(payload)

		messages.append(
			GmailMessage(
				message_id=full_message.get("id", item["id"]),
				thread_id=full_message.get("threadId", ""),
				subject=subject,
				sender=sender,
				date=date,
				snippet=full_message.get("snippet", ""),
				body=body,
				label_ids=full_message.get("labelIds", []),
			)
		)

	return messages


def summarize_results(user_query: str, plan: Dict[str, Any], messages: List[GmailMessage]) -> Dict[str, Any]:
	"""Rank messages locally so the agent always produces a useful answer."""

	query_terms = set(re.findall(r"[a-z0-9@._-]+", user_query.lower()))
	query_terms -= {"the", "a", "an", "to", "for", "of", "in", "on", "and", "or", "is", "are", "be", "can", "you", "mail", "email", "gmail", "send", "show", "give", "me", "first", "latest", "recent", "newest", "last"}

	scored_messages = []
	for index, message in enumerate(messages, start=1):
		haystack = " ".join(
			[
				message.subject,
				message.sender,
				message.date,
				message.snippet,
				message.body[:4000],
			]
		).lower()
		score = sum(1 for term in query_terms if term and term in haystack)
		if index == 1 and plan.get("max_results") == 1:
			score += 5
		if message.subject:
			subject_terms = sum(1 for term in query_terms if term in message.subject.lower())
			score += subject_terms * 2
		scored_messages.append((score, index, message))

	scored_messages.sort(key=lambda item: (item[0], -item[1]), reverse=True)
	top_matches = [item for item in scored_messages if item[0] > 0][:3]

	if not top_matches:
		top_matches = scored_messages[:1]

	answer_lines = []
	if len(messages) == 1:
		answer_lines.append("I found 1 matching email.")
	else:
		answer_lines.append(f"I found {len(messages)} matching emails.")

	best_score, best_index, best_message = top_matches[0]
	answer_lines.append(
		f"Top match: [{best_index}] {best_message.subject or '(no subject)'} from {best_message.sender or 'unknown sender'}."
	)

	relevant_messages = []
	for score, index, message in top_matches:
		matched_terms = sorted(
			{term for term in query_terms if term in (message.subject + " " + message.sender + " " + message.snippet + " " + message.body[:1000]).lower()}
		)
		reason = "matched " + ", ".join(matched_terms[:5]) if matched_terms else "best available match"
		relevant_messages.append({"index": index, "reason": reason, "score": score})

	return {
		"answer": " ".join(answer_lines),
		"relevant_messages": relevant_messages,
	}


def print_results(user_query: str, plan: Dict[str, Any], messages: List[GmailMessage]) -> None:
	summary = summarize_results(user_query, plan, messages)

	print("\nSearch plan")
	print(f"Query: {plan['gmail_query']}")
	print(f"Focus: {plan['focus']}")
	print(f"Matched messages: {len(messages)}")

	print("\nAnswer")
	print(summary.get("answer", ""))

	if plan.get("max_results") == 1 and messages:
		first_message = messages[0]
		print("\nFirst email")
		print(f"Subject: {first_message.subject}")
		print(f"From: {first_message.sender}")
		print(f"Date: {first_message.date}")
		print(f"Snippet: {unescape_snippet(first_message.snippet)}")

	relevant_indices = {
		item.get("index") for item in summary.get("relevant_messages", []) if isinstance(item, dict)
	}

	if relevant_indices:
		print("\nRelevant messages")
		for index, message in enumerate(messages, start=1):
			if index not in relevant_indices:
				continue
			print(f"\n[{index}] {message.subject}")
			print(f"From: {message.sender}")
			print(f"Date: {message.date}")
			print(f"Snippet: {unescape_snippet(message.snippet)}")

	if len(messages) and not relevant_indices:
		print("\nRaw matches")
		for index, message in enumerate(messages, start=1):
			print(f"\n[{index}] {message.subject}")
			print(f"From: {message.sender}")
			print(f"Date: {message.date}")
			print(f"Snippet: {unescape_snippet(message.snippet)}")

	follow_up = summary.get("follow_up")
	if follow_up:
		print("\nFollow-up")
		print(follow_up)


def unescape_snippet(text: str) -> str:
	"""Clean common HTML entities from Gmail snippets before printing."""

	return re.sub(r"\s+", " ", html.unescape(text or "")).strip()


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Plan a Gmail search from a natural-language query.")
	parser.add_argument("query", nargs="?", help="What do you want to find in Gmail?")
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	user_query = args.query or input("Ask Gmail agent: ").strip()

	if not user_query:
		raise SystemExit("No query provided.")

	try:
		service = load_gmail_service()
	except FileNotFoundError as error:
		print(error)
		raise SystemExit(1)
	plan = build_query_plan(user_query)
	messages = fetch_messages(service, plan["gmail_query"], plan["max_results"])

	if not messages:
		print("No matching Gmail messages were found.")
		return

	print_results(user_query, plan, messages)


if __name__ == "__main__":
	main()
