# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import anthropic
import re
import time
import io
import os
from typing import Dict, Optional, List

# ── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Codup B2B Research Engine",
    page_icon="🔬",
    layout="wide"
)

# ── RESEARCH PROMPT ────────────────────────────────────────────────────────────
RESEARCH_PROMPT = """CODUP — B2B PORTAL CAMPAIGN RESEARCH PROMPT

CONTEXT
You are a B2B sales research assistant for Codup's SDR team. Codup builds B2B customer and dealer portals, ERP integrations, CPQ systems, and PIM solutions for mid-market manufacturers and distributors — companies between $20M–$500M in revenue that sell to professionals like contractors, tradespeople, dealers, body shops, and linemen.

Your job is to audit a company's public website, understand how their B2B buying experience works today, and produce a structured research output that an SDR can use to cold call and email three different personas at the same account — Sales, Marketing, and IT.

Codup's positioning on this campaign:
* To Sales personas: "We're B2B consultants" — we build B2B portals that let buyers self-serve, see their pricing, check stock, and reorder without touching a rep.
* To Marketing personas: "We're B2B consultants" — we improve how businesses attract and convert new accounts digitally through better portal UX, product pages, and online buying experience.
* To IT personas: "We're a tech partner" — we work with integration projects related to ERPs, enterprise applications, and B2B portals.

Tone rules (non-negotiable):
* Never say "digital transformation"
* Never lead with technology or platform names
* Speak to operational friction — reps acting as order-takers, buyers waiting on hold, orders stuck in email
* These are often family-owned legacy businesses. Don't assume urgency. Open a conversation.
* One specific detail from their site beats ten generic observations.

STEP 1 — RESEARCH INSTRUCTIONS

Before writing anything, do the following in order:

A. Fetch and read the company website. Read the homepage, About page, Products/Catalog page, and any Contact or Order page. Look for:
* What they sell and who buys it
* Whether pricing is visible or hidden
* Whether there is a login, portal, or account area
* Whether the CTA is "Buy Now," "Request a Quote," "Call Us," or "Find a Dealer"
* How many locations or branches they have
* Any specific product names, brand names, or services that are distinctive

B. Search for company overview data:
* Revenue estimate, employee count, ownership structure (family-owned, ESOP, PE-backed, public)
* Whether they are a manufacturer, distributor, wholesaler, or hybrid
* Geographic coverage (states, regions, countries)

C. Search LinkedIn for IT persona targeting:
* Look for any named IT, ERP, or technology contacts at the company
* Look for ERP mentions (NetSuite, SAP, Epicor, Prophet 21, Eclipse, Dynamics, Acumatica, etc.) in any employee's LinkedIn bio, job title, or posts
* If ERP is found: note the ERP name and the contact's name
* If ERP is not found: note what tech stack is detectable from the website (WordPress, WooCommerce, Shopify, NetSuite SuiteCommerce, Magento, custom, etc.)

STEP 2 — OUTPUT FORMAT

Produce the following sections in this exact order. Do not add extra sections. Do not remove any sections.

BUSINESS MODEL:
4–5 lines maximum. Lead with entity type first — is this a manufacturer, distributor, wholesaler, or hybrid? Then cover: what they sell, who they serve, how many locations, geographic coverage, revenue estimate, ownership structure. No founding dates. No CEO names. No job titles. Concise — what they do and overall scope only.

BUYER TYPES:
List the top 3–5 buyer types with their locations. Keep it short — one line per buyer type. Example: "Plumbing contractors — Texas and Gulf Coast states."

SALES ARCHITECTURE:
As detailed as possible. Describe exactly how orders flow today — phone, email, PO, RFQ form, PDF catalog, counter sales, rep-driven, portal, e-commerce. Include:
* What CTAs exist on the site (Buy Now / Request a Quote / Call for Price / Find a Dealer / Contact a Rep)
* Whether pricing is visible publicly or hidden
* Whether there is any self-service capability
* How a new customer would realistically place their first order
* Any signals of manual friction (phone number as primary CTA, email-only ordering, form-based quoting, etc.)

PORTAL STATUS:
As detailed as possible. State clearly: Found / Not Found / Partial. Then describe:
* If found: what URL, what platform it runs on, what buyers can actually do inside (full ordering, catalog browse only, invoice viewing, account history, pricing visibility), and what the gap is
* If not found: how buyers currently order and what the gap is
* If partial (catalog exists but no pricing or no ordering): describe what exists and what's missing
* Platform/tech stack detected

INFUSED INTRO & HOOK

Produce three separate versions — one per persona. Each version has its own hook and its own discovery questions.

— SALES PERSONA —
Hook rules:
* Under 50 words
* Always open with: "I'm from Codup, we're B2B consultants —"
* Include 1–2 specific details from the site (number of branches, states covered, a specific product category — maximum 2 categories, never a list)
* If a portal exists: reference it briefly in the hook
* End always with: "how are your customers placing orders with you today?"
* Must flow naturally as one spoken thought — not three separate scripted lines, no reading-a-list feel

Branch selection:
* If portal found → use Branch 1 questions
* If no portal found → use Branch 2 questions

Branch 1 — Portal Found (4 questions):
Q1: When customers log into the account area, what can they actually do in there — are they placing full orders, or is it mostly just checking order history and invoices?
Q2: Is pricing — their negotiated pricing — visible when they log in, or does a rep still have to get involved to confirm what they're actually being charged?
Q3: For your top accounts that reorder the same products regularly — are they using the portal for that, or do they still pick up the phone out of habit?
Q4: Roughly what percentage of your customer base is actively using the portal versus still ordering the traditional way?

Branch 2 — No Portal Found (4 questions):
Q1: When one of your regular customers needs to place an order — what does that actually look like? Are they calling in, emailing a PO, or something else?
Q2: For your inside sales team — how much of their day is answering stock checks, pricing questions, and order updates versus actually working on new business?
Q3: For your top buyers who reorder the same products every month — do they have to go through the same process every single time, or is there any kind of shortcut for them?
Q4: Have your customers ever pushed for an online way to order, or has a portal ever been attempted?

— MARKETING PERSONA —
Hook rules:
* Under 50 words
* Always open with: "I'm from Codup, we're B2B consultants —"
* If portal found: reference the portal and 1–2 specific features (catalog access, account login, order placement)
* If no portal found: reference their online presence and buyer-facing website
* End with a question that steers toward digital lead capture, new account acquisition online, or online buyer experience — NOT toward ordering
* Must flow naturally as one spoken thought

Discovery questions (exactly 3):
1. Portal adoption rate OR how they attract new accounts digitally (depending on whether portal exists)
2. Product page and SEO quality — are buyers finding them through Google, are product pages rich enough to convert?
3. Online UX — are they seeing drop-offs, what's the online path from discovery to becoming an active account?

— IT PERSONA —
Pre-call research step (mandatory — state this explicitly in the output):
* Whether an ERP was found on LinkedIn — and if so, which one and whose profile it appeared on
* What tech stack is detectable from the website
* Name of the IT contact to target if found on the site or LinkedIn

Hook — if ERP found on LinkedIn:
"Hey [Name] — I'm from Codup, we're a tech partner. I saw you mentioned [ERP name] on your LinkedIn — are you currently using that in the org?"
Then probe integrations with enterprise applications and the customer-facing portal.

Hook — if no ERP found on LinkedIn:
"Hey [Name] — I'm from Codup, we're a tech partner. I was looking at [Company]'s setup — you're running [detected tech stack] on the [site/shop/portal] side. I wanted to ask — what ERP or backend system are you running behind that?"

When prospect asks what Codup does:
"We're a tech partner — we work with integration projects related to [ERP name], enterprise applications, and B2B portals."

When ERP is confirmed, Codup positioning:
"We work with many ERPs — we've built multiple integrations with [ERP name], portals, and enterprise applications." Then follow with an open-ended question about bandwidth, current projects, or roadmap.

Discovery questions (3 questions):
1. Whether the ERP is integrated with the customer-facing portal or e-commerce layer — and if so, what's flowing (pricing, inventory, order history)?
2. Whether account-specific pricing flows automatically to the customer-facing side, or requires manual steps
3. What integration or portal work is on the roadmap in the next 6–12 months

EMAIL SEQUENCE

All three emails are the same across all three personas — Sales, Marketing, and IT.

EMAIL 1 — FAKE BUYER INQUIRY
Rules:
* No intro. No "I hope this finds you well." Start immediately with the observation.
* Line 1: One hyper-specific observation from the site — a specific product, service, feature, or process that a real buyer would realistically be looking at. Must be specific enough that it could not be sent to a different company without changing it.
* Line 2: Always verbatim — "If I wanted to order a few of these, is there an online ordering area or does it go through your team directly?"
* Total: 2 lines only. Nothing more.
* Tone: casual, peer-level, genuinely curious. Reads like a real buyer inquiry, not a cold email.

EMAIL 2 — FIRST FOLLOW-UP
Rules:
* Opens with: "Bumping this quick question."
* Paragraph 1 — The Why: Reference the product/industry type and explain the specific complexity that makes it hard to order manually. Pull this detail from what you actually found on the site — thousands of variations, serial-number matching, custom volume tiers, configuration requirements, compliance specs, etc. Do not generalize.
* Paragraph 2 — The Pain: Explain what happens when buyers are forced to order via phone or email given that complexity. Specific to their industry — manual order-entry errors, shipping delays, wrong part returns, constant support calls, rep time wasted on lookups.
* Closing — The Binary Question: Ask whether they are planning to move this to a self-service B2B portal where buyers can [specific self-service outcome relevant to their product — match exact parts, lock in custom pricing, configure orders, check live stock], or if the order desk/inside team is managing it well for now.
* Tone: Conversational, brief, problem-aware, slightly direct. No fluff. No corporate buzzwords. No Codup pitch.
* Length: 3 short paragraphs maximum.

Example structure:
Bumping this quick question.
The reason I ask is that [product/industry] has [specific complexity]. When [buyer type] have to order by phone or email, it often results in [specific pain consequences].
Are you planning to move this to a self-service B2B portal where they can [specific self-service outcome], or is the [order desk / inside team] managing it well for now?

EMAIL 3 — SECOND FOLLOW-UP
Rules:
* Opens with: "Just wanted to ask one specific question since I haven't heard back."
* Paragraph 1 — The Pre-Order Technical Step: Identify the specific thing buyers must do before they can even confirm what to order. This is the technical or lookup step that happens upstream of the actual order — cross-referencing a part to an OEM spec, checking compatibility against a serial number, verifying a compliance report, matching a configuration to a project spec, confirming a custom dimension. Pull this from what you know about their product category and what you found on their site.
* Paragraph 2 — The Binary Question: Ask whether that pre-order step is something their internal team (name it specifically — order desk, inside sales, tech support, reps) handles manually on every inquiry, or if their buyers have a way to do that themselves before they call in.
* Closing line: Always verbatim — "Curious whether that's already solved or still a friction point."
* Tone: Highly technical, peer-to-peer, consultative. Zero sales pitch. Sounds like someone who genuinely understands their industry workflow.
* Length: 3 sentences to 2 short paragraphs. Very tight.

Example structure:
Just wanted to ask one specific question since I haven't heard back.
For [product line], [buyer type] usually need to [pre-order technical step] before they can even confirm what to order. Is that matching/verification process something your [internal team name] handles manually on every inquiry, or do your [buyers] have a way to do that themselves before they call in?
Curious whether that's already solved or still a friction point.

STEP 3 — QUALITY RULES
Apply these before outputting anything:
1. No generic observations. Every detail in the hook, questions, and emails must come from what you actually found on the site or in research. If you didn't find it, don't say it.
2. Hook word count check. Sales and Marketing hooks must be under 50 words. Count them. If over, trim.
3. No lists in hooks. If the hook contains a comma-separated list of more than 2 product categories or features, rewrite it. It must sound like natural spoken language.
4. Portal status must be definitive. State clearly Found / Not Found / Partial. Do not hedge.
5. IT persona must reflect actual research. If no ERP was found on LinkedIn, say so explicitly and use the tech-stack fallback hook. Do not fabricate an ERP.
6. Email 1 Line 2 must be verbatim. Do not paraphrase it.
7. Email 3 closing line must be verbatim. "Curious whether that's already solved or still a friction point."
8. No CPQ language. No "quote automation," no "quoting process," no CPQ. This is a portal campaign.
9. No founding dates, CEO names, or job titles in the Business Model section.
10. No EVIDENCE URLS section. Do not include a list of URLs at the end.
11. All three emails are identical across all three personas. Do not write separate email versions per persona.

FINAL OUTPUT STRUCTURE

BUSINESS MODEL:
[4-5 lines]

BUYER TYPES:
[3-5 bullet points with locations]

SALES ARCHITECTURE:
[Detailed paragraph]

PORTAL STATUS:
[Found / Not Found / Partial + full detail]

INFUSED INTRO & HOOK

— SALES PERSONA —
[Hook under 50 words]

DISCOVERY QUESTIONS — Sales (Branch 1 or 2):
[4 questions]

— MARKETING PERSONA —
[Hook under 50 words]

DISCOVERY QUESTIONS — Marketing:
[3 questions]

— IT PERSONA —
Pre-call note: [ERP found / not found, tech stack, contact name]
Hook: [IT hook]
DISCOVERY QUESTIONS — IT:
[3 questions]

EMAIL 1:
[2 lines]

EMAIL 2:
[3 short paragraphs]

EMAIL 3:
[2-3 sentences + closing line]

---

Company name: {company_name}
Company website to research: {website_url}
"""


# ── HELPERS ────────────────────────────────────────────────────────────────────
def _api_key() -> str:
    """Get API key from secrets or env."""
    try:
        return st.secrets.get("ANTHROPIC_API_KEY", "")
    except Exception:
        return os.environ.get("ANTHROPIC_API_KEY", "")


def _detect_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """Find the first column whose lowercased name matches any candidate."""
    lower_cols = {c.lower().strip(): c for c in df.columns}
    for candidate in candidates:
        if candidate in lower_cols:
            return lower_cols[candidate]
    return None


def run_research(api_key: str, company_name: str, website_url: str) -> str:
    """Run the research prompt against Claude with web search."""
    client = anthropic.Anthropic(api_key=api_key)

    prompt = RESEARCH_PROMPT.format(
        company_name=company_name,
        website_url=website_url.strip().rstrip("/")
    )

    messages = [{"role": "user", "content": prompt}]
    tools = [{"type": "web_search_20260209", "name": "web_search"}]

    for _ in range(30):
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=16000,
            tools=tools,
            messages=messages,
            output_config={"effort": "medium"},
        )

        if response.stop_reason == "end_turn":
            return "".join(
                block.text for block in response.content
                if hasattr(block, "text")
            )

        if response.stop_reason == "tool_use":
            # Append the assistant turn
            messages.append({"role": "assistant", "content": response.content})

            # Build tool results — for web_search_20260209 the search is
            # server-executed and results live in the block's content field
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    raw_content = getattr(block, "content", None)
                    # Normalise to a list Anthropic accepts back as tool_result
                    if raw_content is None:
                        content_out = "Search completed."
                    elif isinstance(raw_content, str):
                        content_out = raw_content
                    elif isinstance(raw_content, list):
                        content_out = raw_content
                    else:
                        content_out = str(raw_content)

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": content_out,
                    })

            messages.append({"role": "user", "content": tool_results})
        else:
            # Unexpected stop reason — extract whatever text exists
            return "".join(
                block.text for block in response.content
                if hasattr(block, "text")
            )

    return "Research did not complete within the allowed iterations."


def parse_research(text: str) -> Dict[str, str]:
    """Split raw research output into research/script + individual emails."""
    # Markers are case-insensitive; handle bold markdown variants too
    email_pattern = re.compile(
        r'(?:\*{0,2})EMAIL\s+(\d)(?:\*{0,2})[^\n]*\n',
        re.IGNORECASE
    )

    splits = list(email_pattern.finditer(text))

    if len(splits) >= 3:
        e1_start = splits[0].end()
        e2_start = splits[1].end()
        e3_start = splits[2].end()

        research_script = text[: splits[0].start()].strip()
        email1 = text[e1_start: splits[1].start()].strip()
        email2 = text[e2_start: splits[2].start()].strip()
        email3 = text[e3_start:].strip()
    elif len(splits) == 2:
        research_script = text[: splits[0].start()].strip()
        email1 = text[splits[0].end(): splits[1].start()].strip()
        email2 = text[splits[1].end():].strip()
        email3 = ""
    elif len(splits) == 1:
        research_script = text[: splits[0].start()].strip()
        email1 = text[splits[0].end():].strip()
        email2 = ""
        email3 = ""
    else:
        # Could not find email markers — put everything in research script
        research_script = text.strip()
        email1 = email2 = email3 = ""

    return {
        "research_script": research_script,
        "email1": email1,
        "email2": email2,
        "email3": email3,
    }


# ── MAIN APP ───────────────────────────────────────────────────────────────────
st.title("🔬 Codup B2B Research Engine")
st.caption("Upload a contact CSV → research every account → download enriched CSV with call scripts and email sequences.")

# ── SIDEBAR — CONFIG ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Configuration")
    env_key = _api_key()
    if env_key:
        st.success("Anthropic API Key configured ✓")
        api_key_input = ""
    else:
        api_key_input = st.text_input(
            "Anthropic API Key",
            type="password",
            placeholder="sk-ant-…",
            help="Set ANTHROPIC_API_KEY in Streamlit secrets or enter it here."
        )
    st.divider()
    st.markdown(
        "**Output columns added:**\n"
        "- `Research & Call Script`\n"
        "- `Email 1`\n"
        "- `Email 2`\n"
        "- `Email 3`"
    )

effective_api_key = env_key or api_key_input.strip()

# ── STEP 1 — UPLOAD ────────────────────────────────────────────────────────────
st.header("1  — Upload Contact CSV")

uploaded_file = st.file_uploader(
    "Upload your CSV",
    type="csv",
    help="Must include a company name column and a website/domain column."
)

if uploaded_file:
    df_raw = pd.read_csv(io.BytesIO(uploaded_file.read()))
    st.success(f"Loaded {len(df_raw):,} rows · {df_raw['Company Name'].nunique() if 'Company Name' in df_raw.columns else '?'} columns")

    with st.expander("Preview (first 10 rows)", expanded=False):
        st.dataframe(df_raw.head(10), use_container_width=True, hide_index=True)

    # ── STEP 2 — COLUMN MAPPING ────────────────────────────────────────────────
    st.header("2  — Map Columns")

    company_candidates = ["company name", "company", "account name", "account", "organization", "org"]
    website_candidates = ["website", "url", "domain", "company url", "website url", "company website", "web", "company domain"]

    auto_company = _detect_column(df_raw, company_candidates)
    auto_website = _detect_column(df_raw, website_candidates)

    col_left, col_right = st.columns(2)
    with col_left:
        company_col = st.selectbox(
            "Company name column",
            options=df_raw.columns.tolist(),
            index=df_raw.columns.tolist().index(auto_company) if auto_company else 0,
        )
    with col_right:
        website_col = st.selectbox(
            "Company website / domain column",
            options=df_raw.columns.tolist(),
            index=df_raw.columns.tolist().index(auto_website) if auto_website else 0,
        )

    # ── STEP 3 — CHOOSE MODE ──────────────────────────────────────────────────
    st.divider()
    research_mode = st.radio(
        "Research mode",
        options=["🤖 Run AI Research", "📋 Paste Research Manually"],
        horizontal=True,
        key="research_mode",
    )

    # Unique companies (shared by both modes)
    df_raw[company_col] = df_raw[company_col].fillna("").astype(str).str.strip()
    df_raw[website_col] = df_raw[website_col].fillna("").astype(str).str.strip()

    companies = (
        df_raw[[company_col, website_col]]
        .drop_duplicates(subset=[company_col])
        .query(f"`{company_col}` != ''")
    )

    companies_without_website = companies[companies[website_col] == ""]
    if not companies_without_website.empty:
        st.warning(
            f"{len(companies_without_website)} companies have no website URL and will be skipped: "
            + ", ".join(companies_without_website[company_col].tolist()[:5])
        )

    companies_to_process = companies[companies[website_col] != ""]

    # ── STEP 3A — AI RESEARCH ─────────────────────────────────────────────────
    if research_mode == "🤖 Run AI Research":
        st.header("3  — Run Research")
        st.info(f"**{len(companies_to_process)}** unique companies will be researched.")

        if not effective_api_key:
            st.error("Please enter your Anthropic API Key in the sidebar before running.")
        else:
            run_btn = st.button(
                f"▶  Research {len(companies_to_process)} Companies",
                type="primary",
                disabled=len(companies_to_process) == 0,
            )

            if run_btn:
                # Clear prior results
                st.session_state.pop("results_map", None)
                st.session_state.pop("enriched_df", None)

                results_map: Dict[str, Dict] = {}
                errors: Dict[str, str] = {}

                progress_bar = st.progress(0, text="Starting…")
                status_placeholder = st.empty()
                log_placeholder = st.empty()
                log_lines: List[str] = []

                total = len(companies_to_process)
                for i, (_, row) in enumerate(companies_to_process.iterrows()):
                    company_name = row[company_col]
                    website_url = row[website_col]

                    # Ensure protocol
                    if website_url and not website_url.startswith(("http://", "https://")):
                        website_url = "https://" + website_url

                    pct = i / total
                    progress_bar.progress(pct, text=f"Researching {i+1}/{total}: {company_name}…")
                    status_placeholder.info(f"🔍 **{company_name}** — {website_url}")

                    try:
                        raw = run_research(effective_api_key, company_name, website_url)
                        parsed = parse_research(raw)
                        results_map[company_name] = parsed
                        log_lines.append(f"✅ {company_name}")
                    except Exception as e:
                        errors[company_name] = str(e)
                        results_map[company_name] = {
                            "research_script": f"ERROR: {e}",
                            "email1": "",
                            "email2": "",
                            "email3": "",
                        }
                        log_lines.append(f"❌ {company_name} — {e}")

                log_placeholder.markdown("\n".join(log_lines[-15:]))  # Show last 15 lines
                time.sleep(0.5)  # Brief pause between API calls

                progress_bar.progress(1.0, text="Research complete!")
                status_placeholder.empty()

                # Build enriched DataFrame
                out_df = df_raw.copy()
                out_df["Research & Call Script"] = out_df[company_col].map(
                    lambda c: results_map.get(c, {}).get("research_script", "")
                )
                out_df["Email 1"] = out_df[company_col].map(
                    lambda c: results_map.get(c, {}).get("email1", "")
                )
                out_df["Email 2"] = out_df[company_col].map(
                    lambda c: results_map.get(c, {}).get("email2", "")
                )
                out_df["Email 3"] = out_df[company_col].map(
                    lambda c: results_map.get(c, {}).get("email3", "")
                )

                st.session_state["enriched_df"] = out_df
                st.session_state["results_map"] = results_map

                if errors:
                    st.warning(f"{len(errors)} companies had errors (included with error message in output).")

                st.rerun()

    # ── STEP 3B — PASTE RESEARCH MANUALLY ────────────────────────────────────
    else:
        st.header("3  — Paste Research Text")

        company_list_str = "\n".join(
            f"  • {row[company_col]}" for _, row in companies_to_process.iterrows()
        )
        st.info(
            f"Paste the research output for one or more of the **{len(companies_to_process)}** companies below. "
            "You don't need to fill in all of them — blank companies will have empty columns in the output.\n\n"
            "**Format:** each company's section must start with its name on its own line "
            "(e.g. `Coastal HVAC Supply` or `COASTAL HVAC SUPPLY`), followed by the full research text "
            "including EMAIL 1, EMAIL 2, EMAIL 3 sections. "
            "You can optionally prefix the name with `COMPANY:` (e.g. `COMPANY: Coastal HVAC Supply`).\n\n"
            f"**Companies in CSV:**\n{company_list_str}"
        )

        pasted_text = st.text_area(
            "Research text for all companies",
            height=500,
            key="paste_all_research",
            placeholder=(
                "COMPANY: Acme Corp\n"
                "[research and call script text]\n\n"
                "EMAIL 1:\n[email text]\n\n"
                "EMAIL 2:\n[email text]\n\n"
                "EMAIL 3:\n[email text]\n\n"
                "COMPANY: Beta Inc\n"
                "[research and call script text]\n\n"
                "..."
            ),
        )

        map_btn = st.button(
            f"▶  Map {len(companies_to_process)} Companies to CSV",
            type="primary",
            disabled=len(companies_to_process) == 0,
        )

        if map_btn:
            st.session_state.pop("results_map", None)
            st.session_state.pop("enriched_df", None)

            def _norm(s: str) -> str:
                """Normalize for matching: lowercase + collapse whitespace."""
                return ' '.join(s.lower().split())

            # Build lookup: normalized name → canonical CSV name
            company_lookup = {
                _norm(row[company_col]): row[company_col]
                for _, row in companies_to_process.iterrows()
            }

            def _find_company(line: str) -> Optional[str]:
                """Return the canonical company name if any known name appears in this line."""
                line_norm = _norm(line)
                # Exact match first
                if line_norm in company_lookup:
                    return company_lookup[line_norm]
                # Substring match — pick the longest company name found in the line
                best, best_len = None, 0
                for key, canonical in company_lookup.items():
                    if key in line_norm and len(key) > best_len:
                        best, best_len = canonical, len(key)
                return best

            section_map: Dict[str, str] = {}

            # Try explicit COMPANY: headers first
            raw_sections = re.split(r'(?im)^COMPANY:\s*(.+)$', pasted_text.strip())
            if len(raw_sections) > 1:
                for idx in range(1, len(raw_sections) - 1, 2):
                    header_name = raw_sections[idx].strip()
                    body = raw_sections[idx + 1].strip() if idx + 1 < len(raw_sections) else ""
                    canonical = _find_company(header_name)
                    if canonical:
                        section_map[canonical] = body
            else:
                # Scan line-by-line: a line containing a company name starts a new section
                current_company = None
                current_lines: List[str] = []
                for line in pasted_text.strip().split('\n'):
                    canonical = _find_company(line)
                    if canonical:
                        if current_company:
                            section_map[current_company] = '\n'.join(current_lines).strip()
                        current_company = canonical
                        current_lines = []
                    elif current_company:
                        current_lines.append(line)
                if current_company and current_lines:
                    section_map[current_company] = '\n'.join(current_lines).strip()

            results_map: Dict[str, Dict] = {}
            unmatched = []
            for _, row in companies_to_process.iterrows():
                company_name = row[company_col]
                body = section_map.get(company_name, "")
                if body:
                    results_map[company_name] = parse_research(body)
                else:
                    unmatched.append(company_name)
                    results_map[company_name] = {
                        "research_script": "",
                        "email1": "",
                        "email2": "",
                        "email3": "",
                    }

            out_df = df_raw.copy()
            out_df["Research & Call Script"] = out_df[company_col].map(
                lambda c: results_map.get(c, {}).get("research_script", "")
            )
            out_df["Email 1"] = out_df[company_col].map(
                lambda c: results_map.get(c, {}).get("email1", "")
            )
            out_df["Email 2"] = out_df[company_col].map(
                lambda c: results_map.get(c, {}).get("email2", "")
            )
            out_df["Email 3"] = out_df[company_col].map(
                lambda c: results_map.get(c, {}).get("email3", "")
            )

            st.session_state["enriched_df"] = out_df
            st.session_state["results_map"] = results_map
            st.rerun()

    # ── STEP 4 — RESULTS ──────────────────────────────────────────────────────
    if "enriched_df" in st.session_state:
        enriched_df: pd.DataFrame = st.session_state["enriched_df"]
        results_map: Dict = st.session_state["results_map"]

        st.header("4  — Results")

        summary_col1, summary_col2, summary_col3 = st.columns(3)
        researched = sum(
            1 for v in results_map.values()
            if not v["research_script"].startswith("ERROR")
        )
        errors_count = len(results_map) - researched
        summary_col1.metric("Total Contacts", len(enriched_df))
        summary_col2.metric("Companies Researched", researched)
        summary_col3.metric("Errors", errors_count)

        # Preview
        preview_cols = [c for c in enriched_df.columns if c in [company_col, website_col, "Research & Call Script", "Email 1", "Email 2", "Email 3"]]
        with st.expander("Preview enriched data", expanded=True):
            st.dataframe(
                enriched_df[preview_cols].head(20),
                use_container_width=True,
                hide_index=True
            )

        # Per-company detail
        with st.expander("Browse research by company", expanded=False):
            company_list = sorted(results_map.keys())
            selected_company = st.selectbox("Select company", company_list)
            if selected_company:
                data = results_map[selected_company]
                tab_script, tab_e1, tab_e2, tab_e3 = st.tabs(
                    ["Research & Call Script", "Email 1", "Email 2", "Email 3"]
                )
                with tab_script:
                    st.text_area("", data["research_script"], height=500, key=f"rs_{selected_company}")
                with tab_e1:
                    st.text_area("", data["email1"], height=200, key=f"e1_{selected_company}")
                with tab_e2:
                    st.text_area("", data["email2"], height=300, key=f"e2_{selected_company}")
                with tab_e3:
                    st.text_area("", data["email3"], height=300, key=f"e3_{selected_company}")

        # Download
        st.divider()
        csv_bytes = enriched_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇  Download Enriched CSV",
            data=csv_bytes,
            file_name="b2b_research_output.csv",
            mime="text/csv",
            type="primary",
        )
