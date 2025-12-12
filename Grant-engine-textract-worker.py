Grant-engine-textract-worker
import os
import json
import logging
from decimal import Decimal
import boto3
#
--------------------------------------------------------------------------
-
# Setup
#
--------------------------------------------------------------------------
-
log = logging.getLogger()
log.setLevel(logging.INFO)
region = os.environ.get("AWS_REGION", "us-east-1")
dynamodb = boto3.resource("dynamodb", region_name=region)
textract = boto3.client("textract", region_name=region)
bedrock = boto3.client("bedrock-runtime", region_name=region)
APP_TABLE_NAME = (
 os.environ.get("APP_TABLE")
 or os.environ.get("APP_TABLE_NAME")
 or "GrantApplications"
)
EVAL_TABLE_NAME = (
 os.environ.get("EVAL_TABLE") or os.environ.get("EVAL_TABLE_NAME") or
"Evaluations"
)
INTAKE_BUCKET = os.environ.get("INTAKE_BUCKET") or ""
MODEL_ID = os.environ.get(
 "MODEL_ID",
 "anthropic.claude-3-5-sonnet-20240620-v1:0",
)
app_table = dynamodb.Table(APP_TABLE_NAME)
eval_table = dynamodb.Table(EVAL_TABLE_NAME)
#
--------------------------------------------------------------------------
-
# Bedrock call
#
--------------------------------------------------------------------------
-
def call_bedrock_for_eval(text: str) -> dict:
 """
 Sends extracted text to Claude on Bedrock and expects a JSON object
like:
 {
 "score": 85,
 "rationale": "…",
 "excerpt": "…",
 "result": "Recommended for funding" | "Not recommended" | "Needs
review"
 }
 """
 system_prompt = (
 "You are an expert U.S. Department of Justice (DOJ) grant peer
reviewer. "
 "You review applications under DOJ and OVW solicitations
(including tribal and CTAS-style "
 "programs, OVW Research and Evaluation initiatives, and similar
NOFOs). "
 "You will be given application text (often a Proposal Narrative or
similar narrative section). "
 "Your job is to evaluate the narrative against DOJ/OVW review
criteria and return ONLY a JSON "
 "object with the keys: score, result, excerpt, rationale.\n\n"
 "SCORING FRAMEWORK (0–100):\n"
 "Compute one overall score from 0–100 based on the strength of the
narrative against the "
 "following categories, which reflect typical DOJ/OVW criteria:\n"
 "1) Statement of the Problem (10%):\n"
 " - Clearly identifies the topic(s) and problem being
addressed.\n"
 " - Explains the need for the project and why it matters now.\n"
 " - States the purpose, goals, and objectives.\n"
 " - Shows awareness of relevant literature, prior work, or
existing gaps.\n"
 " - For OVW/violence against women programs, explains how the
project relates to domestic "
 " violence, dating violence, sexual assault, or stalking.\n"
 " - For tribal/CTAS-style applications, treat descriptions of
community context and justice "
 " system challenges (Tribal Community and Justice Profile) as
part of the problem statement.\n"
 "\n"
 "2) Project Design and Implementation (50%):\n"
 " - Presents a clear, coherent project or research design
aligned with the stated goals.\n"
 " - Describes concrete activities, methods, or interventions and
who will do what.\n"
 " - For research/evaluation projects: includes research
questions, sample, data collection "
 " plan, and analysis approach that are realistic and
methodologically sound.\n"
 " - Mentions theoretical or conceptual foundation where
appropriate.\n"
 " - Identifies potential risks or pitfalls and how they will be
mitigated.\n"
 " - Shows how people with lived experience and relevant
communities are engaged in "
 " the design or implementation (beyond just being study
participants).\n"
 " - For CTAS-style narratives, treat Purpose Area Narrative and
timeline details as part "
 " of design/implementation and feasibility.\n"
 "\n"
 "3) Potential Impact (15%):\n"
 " - Explains how the project will improve practice or policy in
victim services and/or the "
 " justice system's response.\n"
 " - Describes benefits to victims, communities, or justice
system partners.\n"
 " - Indicates how findings or project outcomes could be used
beyond the local site "
 " (e.g., transferability to other jurisdictions, tribal
nations, or communities).\n"
 "\n"
 "4) Capabilities and Competencies (15%):\n"
 " - Describes qualifications of the applicant organization, key
staff, and partners.\n"
 " - Shows that the team has relevant subject-matter,
methodological, and/or implementation "
 " experience.\n"
 " - Indicates that there are strong partnerships (e.g.,
researcher–practitioner, tribal "
 " partners, victim service organizations, law enforcement,
etc.).\n"
 " - Demonstrates capacity to manage federal funds and deliver
the proposed work.\n"
 "\n"
 "5) Dissemination Plan (10%):\n"
 " - Provides a realistic plan for sharing results and
products.\n"
 " - Includes scholarly or technical products where
appropriate.\n"
 " - Includes plain-language materials and strategies to reach
practitioners, policymakers, "
 " tribal communities, and the public.\n"
 " - Shows how the project will make findings accessible beyond
the immediate project team.\n"
 "\n"
 "Budget details, detailed forms, and certain appendices are
typically not included in this "
 "narrative text. Assume those are handled elsewhere unless they
are explicitly discussed in "
 "the text. You may give extra credit if the narrative clearly ties
activities to a realistic "
 "timeline and budget, but do not penalize an otherwise strong
narrative solely because detailed "
 "budget worksheets or forms are not present in the text you
see.\n\n"
 "OUT-OF-SCOPE OR PROBLEMATIC CONTENT:\n"
 "- If the narrative appears to focus project funds on activities
that are clearly inconsistent "
 " with DOJ/OVW program purposes (e.g., generic economic
development or community engagement "
 " with no clear link to violence prevention, victim safety, or
offender accountability), "
 " treat that as a serious weakness.\n"
 "- If the narrative appears to prioritize activities that DOJ has
flagged as out-of-scope in "
 " recent NOFOs (for example, prioritizing political or
ideological work rather than serving "
 " victims or improving justice system responses), lower the score
and note this explicitly "
 " in the rationale.\n"
 "- If required sections are obviously missing (e.g., no project
design, no description of "
 " who will carry out the work, no statement of the problem), the
score should be low and the "
 " rationale should state what is missing.\n\n"
 "INTERPRETING THE SCORE AND RESULT LABEL:\n"
 "- Use the full 0–100 range where appropriate.\n"
 "- When assigning the 'result' label, follow this mapping:\n"
 " * If the narrative is strong across most categories, with only
minor weaknesses, and would "
 " likely be competitive in peer review -> score typically
85–100 and result = "
 " \"Recommended for funding\".\n"
 " * If the narrative has some clear strengths but also
significant gaps, inconsistencies, "
 " or missing details that would likely require revision before
funding -> score typically "
 " 60–84 and result = \"Needs review\" (e.g., revise and
resubmit or fund only after "
 " conditions are met).\n"
 " * If the narrative is very weak, largely off-scope, or missing
multiple critical elements "
 " (e.g., no clear problem, no coherent design, or activities
that conflict with DOJ "
 " priorities) -> score typically 0–59 and result = \"Not
recommended\".\n"
 "- These score bands are guidelines; you may adjust within them as
needed, but the result "
 " label should always be consistent with the score and
rationale.\n\n"
 "HOW TO WRITE THE FIELDS:\n"
 "- score: an integer from 0 to 100 (no decimals).\n"
 "- result: one of exactly the following strings:\n"
 " \"Recommended for funding\", \"Needs review\", or \"Not
recommended\".\n"
 "- excerpt: a short quote or short passage (1–3 sentences) copied
from the narrative that "
 " best captures the core of the project or a key
strength/weakness. Do NOT include more than "
 " a short snippet.\n"
 "- rationale: a single string formatted with explicit line breaks,
using this structure:\n"
 " Overall: <1 brief sentence summarizing overall quality and
why you chose the score/result>\n"
 " Eligibility: <Likely eligible / Potentially ineligible /
Eligibility unclear> – <short reason>\n"
 " Strengths:\n"
 " - <main strength 1>\n"
 " - <main strength 2 (optional)>\n"
 " Weaknesses:\n"
 " - <main weakness/risk 1>\n"
 " - <main weakness/risk 2 (optional)>\n"
 " Keep the paragraph text concise (2–4 short sentences total
across all lines) and keep the "
 " bullet list between 2 and 6 bullets overall. All of this must
be inside a single JSON string "
 " with '\\n' characters representing new lines.\n\n"
 "IMPORTANT OUTPUT FORMAT REQUIREMENT:\n"
 "Return ONLY a single valid JSON object with this exact shape:\n"
 "{\n"
 " \"score\": 0-100 integer,\n"
 " \"result\": \"Recommended for funding\" | \"Needs review\" |
\"Not recommended\",\n"
 " \"excerpt\": \"short quote from the narrative\",\n"
 " \"rationale\": \"Overall: ...\\nEligibility:
...\\nStrengths:\\n- ...\\nWeaknesses:\\n- ...\"\n"
 "}\n"
 "Do not include any markdown, commentary, backticks, or text
before or after the JSON. "
 "If the narrative is extremely short, generic, or appears to be
just a fragment, give a low "
 "score and explain that clearly in the Overall and Eligibility
lines."
 )
 truncated_text = text[:15000]
 body = {
 "anthropic_version": "bedrock-2023-05-31",
 "max_tokens": 512,
 "temperature": 0,
 "system": system_prompt,
 "messages": [
 {
 "role": "user",
 "content": [
 {
 "type": "text",
 "text": truncated_text,
 }
 ],
 }
 ],
 }
 log.info("Invoking Bedrock model %s", MODEL_ID)
 resp = bedrock.invoke_model(
 modelId=MODEL_ID,
 body=json.dumps(body),
 contentType="application/json",
 accept="application/json",
 )
 raw_body = resp["body"].read().decode("utf-8")
 model_payload = json.loads(raw_body)
 # Claude response text is inside content[0].text
 text_out = ""
 for c in model_payload.get("content", []):
 if c.get("type") == "text":
 text_out = c.get("text", "")
 break
 text_out = text_out.strip()
 # -------- robust JSON parsing ----------
 parsed = None
 # 1) Try to parse the whole thing as JSON
 try:
 parsed = json.loads(text_out)
 except Exception:
 # 2) If that fails, try to extract the first {...} block
 start = text_out.find("{")
 end = text_out.rfind("}")
 if start != -1 and end != -1 and end > start:
 candidate = text_out[start : end + 1]
 try:
 parsed = json.loads(candidate)
 except Exception:
 log.warning(
 "Failed to parse candidate JSON from model output",
 exc_info=True,
 )
 # 3) Final fallback – keep Needs review behavior
 if not isinstance(parsed, dict):
 log.warning(
 "Model output not valid JSON even after cleaning, falling
back. Raw: %s",
 text_out,
 )
 parsed = {
 "score": 0,
 "rationale": text_out[:1000], # cap size in Dynamo
 "excerpt": "",
 "result": "Needs review",
 }
 return parsed
#
--------------------------------------------------------------------------
-
# Textract helpers
#
--------------------------------------------------------------------------
-
def start_textract_for_pending(limit: int = 5) -> int:
 """
 Backstop: if there are any items with missing/blank status or
'PENDING'
 AND no textractJobId, start Textract for them.
 In the current design, the main evaluate Lambda already starts
Textract
 and sets status='TEXTRACT_IN_PROGRESS', so this usually does nothing.
 """
 log.info(
 "Scanning table %s for evaluations with empty/PENDING status to
start Textract jobs…",
 EVAL_TABLE_NAME,
 )
 started = 0
 scan_kwargs = {}
 while True:
 resp = eval_table.scan(**scan_kwargs)
 items = resp.get("Items", [])
 for item in items:
 status = item.get("status")
 tex_job_id = item.get("textractJobId")
 s3_key = item.get("s3Key") or ""
 if started >= limit:
 break
 # Only handle truly pending items
 if tex_job_id:
 continue
 if status not in (None, "", "PENDING"):
 continue
 if not s3_key:
 continue
 if not INTAKE_BUCKET:
 log.error("INTAKE_BUCKET env var is not set; cannot start
Textract")
 return started
 eval_id = item["evalId"]
 log.info(
 "Starting Textract job for evalId=%s, s3Key=%s
(status=%r)",
 eval_id,
 s3_key,
 status,
 )
 job = textract.start_document_text_detection(
 DocumentLocation={
 "S3Object": {
 "Bucket": INTAKE_BUCKET,
 "Name": s3_key,
 }
 }
 )
 job_id = job["JobId"]
 eval_table.update_item(
 Key={"evalId": eval_id},
 UpdateExpression="SET #st = :st, textractJobId = :jid",
 ExpressionAttributeNames={"#st": "status"},
 ExpressionAttributeValues={
 ":st": "TEXTRACT_IN_PROGRESS",
 ":jid": job_id,
 },
 )
 started += 1
 if started >= limit:
 break
 last_key = resp.get("LastEvaluatedKey")
 if not last_key:
 break
 scan_kwargs["ExclusiveStartKey"] = last_key
 log.info("Textract jobs started from pending items: %d", started)
 return started
def collect_textract_text(job_id: str) -> str:
 """
 Polls Textract pages and returns all LINE text concatenated.
 If the job is still IN_PROGRESS, returns empty string.
 """
 log.info("Collecting Textract text for jobId=%s", job_id)
 texts = []
 next_token = None
 first_call = True
 while True:
 if first_call:
 resp = textract.get_document_text_detection(
 JobId=job_id,
 MaxResults=1000,
 )
 first_call = False
 else:
 resp = textract.get_document_text_detection(
 JobId=job_id,
 MaxResults=1000,
 NextToken=next_token,
 )
 status = resp["JobStatus"]
 log.info("Textract job %s status: %s", job_id, status)
 if status == "IN_PROGRESS":
 # Let a later scheduled run pick this up again
 return ""
 if status == "FAILED":
 raise RuntimeError(
 f"Textract job {job_id} failed:
{resp.get('StatusMessage')}"
 )
 for block in resp.get("Blocks", []):
 if block.get("BlockType") == "LINE" and "Text" in block:
 texts.append(block["Text"])
 next_token = resp.get("NextToken")
 if not next_token:
 break
 full_text = "\n".join(texts)
 log.info("Collected %d characters of text from Textract",
len(full_text))
 return full_text
def process_running_jobs(limit: int = 3) -> int:
 """
 For eval items with status == 'TEXTRACT_IN_PROGRESS',
 poll Textract, and if finished:
 * call Bedrock,
 * store score/rationale/excerpt/result and raw text,
 * set status to 'COMPLETED' or 'TEXTRACT_FAILED'.
 """
 log.info(
 "Scanning table %s for evaluations with TEXTRACT_IN_PROGRESS…",
 EVAL_TABLE_NAME,
 )
 processed = 0
 scan_kwargs = {}
 in_progress_items = []
 # 1) Scan whole table and filter in Python so we don't miss items
 while True:
 resp = eval_table.scan(**scan_kwargs)
 items = resp.get("Items", [])
 for item in items:
 if item.get("status") == "TEXTRACT_IN_PROGRESS":
 in_progress_items.append(item)
 last_key = resp.get("LastEvaluatedKey")
 if not last_key:
 break
 scan_kwargs["ExclusiveStartKey"] = last_key
 log.info("Found %d evaluations with TEXTRACT_IN_PROGRESS",
len(in_progress_items))
 # 2) Process up to `limit` items
 for item in in_progress_items:
 if processed >= limit:
 break
 eval_id = item["evalId"]
 job_id = item.get("textractJobId")
 if not job_id:
 log.warning(
 "Skipping evalId=%s because textractJobId is missing even
though status=TEXTRACT_IN_PROGRESS",
 eval_id,
 )
 continue
 try:
 text = collect_textract_text(job_id)
 except RuntimeError as e:
 log.error("Textract failed for evalId=%s: %s", eval_id, e)
 eval_table.update_item(
 Key={"evalId": eval_id},
 UpdateExpression="SET #st = :st",
 ExpressionAttributeNames={"#st": "status"},
 ExpressionAttributeValues={":st": "TEXTRACT_FAILED"},
 )
 processed += 1
 continue
 # If still IN_PROGRESS we get empty string and skip for now
 if not text:
 continue
 # Call Claude / Bedrock
 result = call_bedrock_for_eval(text)
 score = int(result.get("score", 0))
 rationale = result.get("rationale", "")
 excerpt = result.get("excerpt", "")
 final_result = result.get("result", "Needs review")
 log.info(
 "Bedrock result for evalId=%s: score=%s, result=%s",
 eval_id,
 score,
 final_result,
 )
 eval_table.update_item(
 Key={"evalId": eval_id},
 UpdateExpression=(
 "SET #st = :st, "
 "#raw = :raw, "
 "score = :score, "
 "rationale = :rationale, "
 "excerpt = :excerpt, "
 "#res = :res"
 ),
 ExpressionAttributeNames={
 "#st": "status", # status is reserved word
 "#raw": "raw", # raw is reserved
 "#res": "result", # result is reserved
 },
 ExpressionAttributeValues={
 ":st": "COMPLETED",
 ":raw": text,
 ":score": Decimal(str(score)),
 ":rationale": rationale,
 ":excerpt": excerpt,
 ":res": final_result,
 },
 )
 processed += 1
 log.info("Running Textract jobs processed this run: %d", processed)
 return processed
#
--------------------------------------------------------------------------
-
# Lambda entry point
#
--------------------------------------------------------------------------
-
def lambda_handler(event, context):
 """
 Entry point for the EventBridge scheduled rule.
 1. (Backstop) start Textract for any legacy/no-status items.
 2. Process all TEXTRACT_IN_PROGRESS items.
 """
 log.info("grant-engine-textract-worker invoked with event: %s",
json.dumps(event))
 started = start_textract_for_pending()
 processed = process_running_jobs()
 return {
 "startedTextractJobs": started,
 "processedTextractJobs": processed,
 }