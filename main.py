import json
from dotenv import load_dotenv
load_dotenv()
import re
import os
import vertexai
from vertexai.preview.generative_models import GenerativeModel
from vertexai.preview.generative_models import (FunctionDeclaration, Tool) 

vertexai.init(project=os.getenv("GOOGLE_CLOUD_PROJECT"), location=os.getenv("GOOGLE_CLOUD_LOCATION"))

def get_site_rules(site: str):
    site = site.strip().title()
    with open("storage/rules.json", "r") as f:
        data = json.load(f)
   
    return data.get(site, {"error": "Mentioned location is not present in the system."})
   
get_site_rules_decl = FunctionDeclaration(
    name="get_site_rules",
    description="Get approval limit and banned vendors for a site",
    parameters={
        "type": "object",
        "properties": {
            "site": {
                "type": "string",
                "description": "Construction site name"
            }
        },
        "required": ["site"]
    }
)

tools = [Tool(function_declarations=[get_site_rules_decl])]

def check_approval(total_cost: int, rules: dict):
    """Check approval against monetary approval_limit in rules."""
    approval_limit = rules.get("approval_limit", 0)
    exceeds = total_cost > approval_limit

    if exceeds:
        message = "Cost exceeds limit. Awaiting Manager Approval"
    else:
        message = "Approved, the cost is within approval limit."

    return {
        "exceeds": exceeds,
        "message": message,
        "approval_limit": approval_limit,
        "total_cost": total_cost,
    }


def extract_amount(user_input: str):
    match = re.search(r"(\d+)", user_input)
    return int(match.group(1)) if match else None


def detect_banned_terms(user_input: str, rules: dict):
    text = user_input
    mentioned_vendor_names = []

    # check existing banned vendors mentioned explicitly
    for vendor in rules.get("banned_vendors", []):
        if vendor.lower() in text.lower():
            mentioned_vendor_names.append(vendor)

    # extract vendor names that end with 'cement' or 'cements'
    # match sequences of words that end with 'cement' or 'cements'
    vendor_matches = re.findall(r"([A-Za-z&\-\.']+(?:\s+[A-Za-z&\-\.']+)*\s+cements?)", text, flags=re.IGNORECASE)
    for v in vendor_matches:
        v_clean = v.strip().rstrip('.,')
        # skip matches that contain digits or obvious user-phrases (like 'i want', 'bags', 'want')
        if re.search(r"\d", v_clean):
            continue
        low = v_clean.lower()
        skip_tokens = ["i ","want", "bags", "from ", "need", "please", "the ", "will ", "has ", "for "]
        if any(tok in low for tok in skip_tokens):
            continue
        # normalize spacing
        v_norm = ' '.join(v_clean.split())
        if v_norm and v_norm not in mentioned_vendor_names:
            mentioned_vendor_names.append(v_norm)

    # detect generic phrases like 'banned cement' or similar
    generic_banned = any(phrase in text.lower() for phrase in ["banned cement", "banned cements", "banned vendor", "banned vendors"]) 

    return {
        "mentioned_banned": bool(mentioned_vendor_names) or generic_banned,
        "mentioned_vendor_names": mentioned_vendor_names
    }


def load_vendors():
    path = os.path.join("storage", "mock_vendors.json")
    try:
        with open(path, "r", encoding="utf-8") as vf:
            return json.load(vf)
    except Exception:
        return {}

model = GenerativeModel(
    "gemini-2.5-flash",
    system_instruction=(
        """You are a procurement assistant. 
        If a site is mentioned, call get_site_rules to fetch rules. 
        Always respond with something.
        keep kind words and keep it short 2-3 words not long sentences."""
    )
)

# simple in-memory context for last seen amount
last_amount = None
last_site = None


def ingest_site_rules_from_text(user_input: str):
    """Parse a user sentence that declares site rules and persist them to storage/rules.json.

    Expected to handle inputs like:
    "For the Pune site, the maximum approval limit is ₹40,000 and we strictly avoid 'BadRock Cements' due to quality issues."
    """
    # parse site name (word before 'site')
    site_match = re.search(r"for the\s+([A-Za-z &\-\.']+)\s+site", user_input, flags=re.IGNORECASE)
    if not site_match:
        site_match = re.search(r"([A-Za-z &\-\.']+)\s+site", user_input, flags=re.IGNORECASE)

    if site_match:
        site = site_match.group(1).strip().title()
    else:
        return {"error": "Could not detect site name in input."}

    # parse approval limit (look for currency amounts)
    amt_match = re.search(r"₹?\s*([0-9\.,]+)", user_input)
    approval_limit = None
    if amt_match:
        amt_str = amt_match.group(1)
        cleaned = re.sub(r"[^0-9]", "", amt_str)
        if cleaned:
            try:
                approval_limit = int(cleaned)
            except ValueError:
                approval_limit = None

    # parse banned vendors - quoted or names containing 'cement'
    banned = []
    for q in re.findall(r"'([^']+)'|\"([^\"]+)\"", user_input):
        # q is tuple, one of entries will be populated
        name = q[0] or q[1]
        if name:
            banned.append(name.strip())

    # also capture phrases that end with cement(s)
    for m in re.findall(r"([A-Za-z&\-\.']+(?:\s+[A-Za-z&\-\.']+)*\s+cements?)", user_input, flags=re.IGNORECASE):
        v = m.strip().rstrip('.,')
        if v and v not in banned:
            banned.append(v)

    # load existing rules file (create if missing)
    rules_path = os.path.join("storage", "rules.json")
    try:
        if os.path.exists(rules_path):
            with open(rules_path, "r", encoding="utf-8") as rf:
                rules_data = json.load(rf)
        else:
            rules_data = {}
    except Exception:
        rules_data = {}

    rules_data.setdefault(site, {})
    if approval_limit is not None:
        rules_data[site]["approval_limit"] = approval_limit
    if banned:
        # normalize banned vendor names
        rules_data[site]["banned_vendors"] = [b for b in banned]

    # ensure default structure
    rules_data[site].setdefault("banned_vendors", rules_data[site].get("banned_vendors", []))
    rules_data[site].setdefault("approval_limit", rules_data[site].get("approval_limit", 0))

    with open(rules_path, "w", encoding="utf-8") as wf:
        json.dump(rules_data, wf, indent=2, ensure_ascii=False)

    return {"site": site, "approval_limit": rules_data[site]["approval_limit"], "banned_vendors": rules_data[site]["banned_vendors"]}


def find_site_in_input(user_input: str):
    try:
        with open(os.path.join("storage", "rules.json"), "r", encoding="utf-8") as rf:
            all_rules = json.load(rf)
    except Exception:
        return None

    text = user_input.lower()
    for site in all_rules.keys():
        # match site as whole word
        if re.search(r"\b" + re.escape(site.lower()) + r"\b", text):
            return site
    return None

def process_site_request(site: str, user_input: str):
    global last_amount, last_site
    site_key = site.strip().title()
    result = get_site_rules(site_key)
    if isinstance(result, dict) and result.get("error"):
        print(result.get("error"))
        return

    # determine amount: explicit in this input preferred, otherwise reuse last_amount for follow-ups
    amt = extract_amount(user_input)
    is_followup = bool(re.match(r"^\s*(for|in|at)\b", user_input, flags=re.IGNORECASE)) or len(user_input.strip()) <= 20 or site.lower() in user_input.lower()
    user_amount = amt if amt is not None else (last_amount if is_followup else None)

    if user_amount is None:
        print("Please specify the required number of bags.")
        return

    # update memory
    last_amount = user_amount
    last_site = site_key

    # compute vendor costs and pick cheapest acceptable vendor
    rules = result
    vendors = load_vendors()
    banned_vendors = [b.lower() for b in rules.get("banned_vendors", [])]

    # build cost list
    vendor_options = []
    for vname, vinfo in vendors.items():
        # skip banned vendors
        if vname.lower() in banned_vendors:
            # explicit rejection for banned vendor
            continue
        unit = vinfo.get("unit_price") or vinfo.get("price_per_bag") or 0
        total = unit * user_amount
        vendor_options.append({"name": vname, "unit_price": unit, "total_cost": total})

    if not vendor_options:
        print("No acceptable vendors available for this site (all vendors banned).")
        return

    # choose cheapest acceptable
    vendor_options.sort(key=lambda x: x["total_cost"])
    chosen = vendor_options[0]

    approval_result = check_approval(chosen["total_cost"], rules)

    # show results
    # explicitly note rejected cheapest vendor if it was banned
    # for demo purposes, show chosen vendor and approval status
    print(f"Chosen vendor: {chosen['name']} — Total: {chosen['total_cost']}")
    print(approval_result["message"])


while True:
    user_input = input("user: ")

    if user_input.lower() in ["exit", "quit"]:
        print("Thank you for your time !")
        break
    # detect ingestion/turn-1 style inputs and persist rules
    if any(k in user_input.lower() for k in ["approval limit", "maximum approval limit", "avoid", "strictly avoid", "banned"]):
        ing = ingest_site_rules_from_text(user_input)
        if ing and not ing.get("error"):
            print(f"Saved rules for site {ing['site']}: limit={ing['approval_limit']}, banned={ing['banned_vendors']}")
            continue
        else:
            # not an ingestion sentence; continue to normal flow
            pass
    # remember any amount mentioned in this turn for later context
    amount_in_turn = extract_amount(user_input)
    if amount_in_turn is not None:
        last_amount = amount_in_turn

    # fallback: if user explicitly mentions a site in the input, handle it directly
    fallback_site = find_site_in_input(user_input)
    if fallback_site:
        process_site_request(fallback_site, user_input)
        continue

    response = model.generate_content(
        user_input,
        tools=tools
    )

    if response.candidates[0].content.parts:
        part = response.candidates[0].content.parts[0]
        if part.function_call:
            tool_call = part.function_call
            process_site_request(tool_call.args["site"], user_input)
        else:
            print(part.text)
    else:
        print("No response")

