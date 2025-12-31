import os
import json
import tempfile
import webbrowser
from typing import List, Dict, Any, Tuple

import pandas as pd
import requests
from neo4j import GraphDatabase
from pyvis.network import Network
from flask import Flask, request, jsonify
from flask_cors import CORS

# ---------------------------
# Configuration (use env vars)
# ---------------------------
# --- AI Configuration ---
AI_API_URL = os.getenv(
    "AI_API_URL",
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-05-20:generateContent"
)

AI_API_KEY = os.getenv("AI_API_KEY")
if not AI_API_KEY:
    AI_API_KEY = input("Enter your AI_API_KEY: ").strip()

# --- Neo4j Configuration ---
NEO4J_URI = os.getenv("NEO4J_URI")
if not NEO4J_URI:
    NEO4J_URI = input("Enter your Neo4j URI (e.g. neo4j+s://your-instance.databases.neo4j.io): ").strip()

NEO4J_USER = os.getenv("NEO4J_USER")
if not NEO4J_USER:
    NEO4J_USER = input("Enter your Neo4j username: ").strip()

NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
if not NEO4J_PASSWORD:
    NEO4J_PASSWORD = input("Enter your Neo4j password: ").strip()


# Flask app
app = Flask(__name__)
CORS(app)

# ---------------------------
# Utilities: heuristics & AI
# ---------------------------

def choose_identifier_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Heuristic to pick identifier columns for each inferred entity.
    Returns dict: {entity_label: [col1, col2, ...]}
    """
    id_candidates = {}
    cols = list(df.columns)
    # Basic heuristics: columns with 'id' or 'Id' or 'code' or 'email' are identifiers
    for col in cols:
        low = col.lower()
        if "id" in low or "code" in low or "email" in low or "uuid" in low:
            # treat this column as identifier for an entity with same name as column minus suffix
            label = col.replace("_id", "").replace("Id", "").replace("id", "").strip() or "Entity"
            id_candidates[label.title()] = [col]
    # If none found, pick up to two non-numeric string columns as identifiers per guessed entity later
    return id_candidates


def infer_schema_heuristic(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Create a simple, deterministic mapping (fallback) from rows -> Cypher MERGE queries.
    Rules:
    - Treat columns that look like entities (contain 'name', 'person', 'actor', 'company', etc OR capitalized words)
      as separate nodes.
    - Treat numeric/date/rating columns as properties.
    - If two entity-like columns appear in a row, create a relationship between them named by combining labels.
    - Parameterize queries and return JSON-like list of {"query", "params"} per row.
    """
    commands = []
    df2 = df.fillna("").astype(str)
    cols = df.columns.tolist()

    # Identify entity-like columns: heuristic = contains "name" or non-numeric and short cardinality > 1
    entity_cols = []
    prop_cols = []
    for col in cols:
        sample = df2[col].iloc[:50].tolist()
        # if many unique values and non-numeric, treat as entity-like
        uniq = len(set(sample))
        is_numeric = True
        for v in sample:
            try:
                float(v)
            except:
                is_numeric = False
                break
        low = col.lower()
        if ("name" in low or "person" in low or "actor" in low or "director" in low or "company" in low or uniq > 1 and not is_numeric):
            entity_cols.append(col)
        else:
            prop_cols.append(col)

    # fallback if no entity cols found: pick first two non-numeric columns
    if not entity_cols:
        for col in cols:
            try:
                pd.to_numeric(df2[col].iloc[:20])
                # numeric -> property
                prop_cols.append(col)
            except:
                entity_cols.append(col)
            if len(entity_cols) >= 2:
                break
        # remaining to properties
        for col in cols:
            if col not in entity_cols:
                prop_cols.append(col)

    # Build per-row Cypher commands
    for idx, row in df2.iterrows():
        params = {}
        node_placeholders = {}
        # create nodes for entity columns
        for ecol in entity_cols:
            label = "".join([w.capitalize() for w in ecol.split("_")]) or "Entity"
            # pick an identifier property (prefer col itself)
            ident_prop = "name" if "name" in ecol.lower() else ecol
            node_key = f"{label}_{ecol}"
            node_placeholders[ecol] = {"label": label, "ident_prop": ident_prop, "param_key": f"{node_key}_val"}
            params[f"{node_key}_val"] = row[ecol]

        # collect node property strings to set on ON CREATE SET
        # and create relationships between all entity pairs (simple)
        # node MERGE statements
        node_merges = []
        for ecol, meta in node_placeholders.items():
            label = meta['label']
            ident = meta['ident_prop']
            pk = meta['param_key']
            # use MERGE on the identifier property
            node_merges.append(f"MERGE ({label.lower()}:{label} {{{ident}: ${pk}}})")
        # relationship merges: for each unordered pair, create relationship label
        rel_merges = []
        rel_props = {}
        entity_keys = list(node_placeholders.keys())
        for i in range(len(entity_keys)):
            for j in range(i + 1, len(entity_keys)):
                a = node_placeholders[entity_keys[i]]
                b = node_placeholders[entity_keys[j]]
                rel_label = f"{a['label'].upper()}_{b['label'].upper()}"
                a_var = a['label'].lower()
                b_var = b['label'].lower()
                rel_merges.append(f"MERGE ({a_var}:{a['label']} {{{a['ident_prop']}: ${a['param_key']}}}) "
                                  f"MERGE ({b_var}:{b['label']} {{{b['ident_prop']}: ${b['param_key']}}}) "
                                  f"MERGE ({a_var})-[:{rel_label}]->({b_var})")
        # If no relationships (single entity), just ensure node created and set properties
        if node_merges and rel_merges:
            # Prefer rel_merges as they include merges for both nodes
            for rm in rel_merges:
                commands.append({"query": rm, "params": params.copy()})
        elif node_merges:
            # set properties from prop_cols as ON CREATE SET
            for nm in node_merges:
                # append ON CREATE SET for properties
                on_create_set = []
                pparams = params.copy()
                for pcol in prop_cols:
                    val = row[pcol]
                    pkey = f"p_{pcol}"
                    pparams[pkey] = val
                    on_create_set.append(f"{nm.split(' ')[1].split(':')[0]}.{pcol} = ${pkey}")
                query = nm
                if on_create_set:
                    query += " ON CREATE SET " + ", ".join(on_create_set)
                commands.append({"query": query, "params": pparams})
    return commands


def build_ai_prompt(df: pd.DataFrame) -> str:
    """
    Principled, general prompt for Gemini to turn ANY tabular dataset into
    parameterized MERGE Cypher commands.
    """
    sample = df.head(8).fillna("").astype(str).to_string()
    prompt = f"""
You are an expert Neo4j data modeller. Convert the sample tabular data into a clean, well-connected Neo4j Cypher ingestion plan.
Return **only** a JSON array of objects. Each object must have two keys:
  - "query" : a single parameterized Cypher MERGE/ON CREATE SET statement that is idempotent.
  - "params" : a JSON object with parameter values (strings/numbers) for that row.

Rules (very important):
1) Treat columns that represent entities (names, ids, codes, emails, person/company/product-like values) as nodes.
2) Treat numeric, date, rating, and descriptive columns as properties (do NOT make them separate nodes).
3) Prefer an explicit id column as the MERGE key (column name containing "id", "uuid", "email", or "code"). If none exists, MERGE on a reasonable surrogate like "name" or a combination of columns but avoid using volatile text where possible.
4) When two or more entity-like columns co-occur in the same row, create a relationship between them. Relationship type SHOULD be an UPPERCASE name using underscores (e.g., PURCHASED, ACTED_IN).
5) Relationships may carry properties (e.g., role, date, price) taken from other columns.
6) Use MERGE for nodes and relationships. Use ON CREATE SET to populate other properties.
7) Keep queries compact and parameterized; each object's params should correspond to exactly the placeholders in query.
8) Do NOT output explanatory text or markdown — output valid JSON only.

Sample Data:
{sample}
"""
    return prompt


def call_ai_for_schema(df: pd.DataFrame, max_retries: int = 1) -> List[Dict[str, Any]]:
    """
    Call Gemini to get JSON array of Cypher commands. If AI key missing or call fails,
    return empty list (caller will fallback to heuristic).
    """
    if not AI_API_KEY:
        print("AI_API_KEY missing — skipping AI call.")
        return []

    prompt = build_ai_prompt(df)
    headers = {'Content-Type': 'application/json'}
    payload = {"contents": [{"parts": [{"text": prompt}]}]}

    full_api_url = f"{AI_API_URL}?key={AI_API_KEY}"
    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(full_api_url, headers=headers, data=json.dumps(payload), timeout=30)
            resp.raise_for_status()
            rj = resp.json()
            # robust extraction
            content_text = (
                rj.get('candidates', [{}])[0]
                .get('content', {})
                .get('parts', [{}])[0]
                .get('text', '')
            )
            cleaned = content_text.strip()
            # remove code fences if present
            if cleaned.startswith("```"):
                cleaned = cleaned.split("```", 2)[-1].strip()
            # attempt to parse JSON
            try:
                parsed = json.loads(cleaned)
                if isinstance(parsed, list):
                    return parsed
                else:
                    print("AI returned JSON that is not a list. Falling back.")
                    return []
            except json.JSONDecodeError as e:
                print("AI output JSON decode error:", e)
                print("Raw AI output:", cleaned[:1000])
                # try to find the first JSON array in text
                start = cleaned.find("[")
                end = cleaned.rfind("]")
                if start != -1 and end != -1 and end > start:
                    sub = cleaned[start:end+1]
                    try:
                        parsed = json.loads(sub)
                        return parsed
                    except:
                        pass
                # otherwise retry once
        except Exception as e:
            print("AI call error:", e)
            if attempt < max_retries:
                print("Retrying AI call...")
                continue
            return []
    return []


# ---------------------------
# Neo4j ingestion & visualization
# ---------------------------

def ensure_constraints(uri: str, user: str, password: str, labels_and_keys: List[Tuple[str, str]] = None):
    """
    Optionally create uniqueness constraints for common labels based on label/key pairs.
    labels_and_keys: list of (Label, propertyKey)
    """
    labels_and_keys = labels_and_keys or []
    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        with driver.session(database="neo4j") as session:
            for label, key in labels_and_keys:
                # version-safe Cypher for constraint creation
                q = f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.{key} IS UNIQUE"
                try:
                    session.run(q)
                except Exception as e:
                    print(f"Constraint creation error for {label}.{key}: {e}")
    finally:
        driver.close()


def load_to_neo4j(cypher_commands: List[Dict[str, Any]], df: pd.DataFrame, credentials: Dict[str, str]):
    uri = credentials.get('uri', NEO4J_URI)
    user = credentials.get('user', NEO4J_USER)
    password = credentials.get('password', NEO4J_PASSWORD)

    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        with driver.session(database="neo4j") as session:
            print(f"Executing {len(cypher_commands)} Cypher commands...")
            for i, cmd in enumerate(cypher_commands):
                q = cmd.get('query')
                params = cmd.get('params', {}) or {}
                if not q or not isinstance(q, str):
                    print(f"Skipping invalid command #{i+1}")
                    continue
                try:
                    session.run(q, **params)
                except Exception as e:
                    print(f"Error executing command #{i+1}: {e}\nQuery: {q}\nParams: {params}")
    finally:
        driver.close()


def visualize_graph_html(uri: str, user: str, password: str, limit: int = 250) -> str:
    """
    Query Neo4j and return PyVis HTML as a string. Improves labels, relationship types, colors.
    """
    driver = GraphDatabase.driver(uri, auth=(user, password))
    nodes = {}
    rels = []
    try:
        with driver.session(database="neo4j") as session:
            results = session.run(f"MATCH (n)-[r]->(m) RETURN n, r, m LIMIT {limit}")
            for rec in results:
                n = rec["n"]
                m = rec["m"]
                r = rec["r"]
                for node in (n, m):
                    nid = node.element_id
                    labels = list(node.labels)
                    label_text = " / ".join(labels) if labels else "Node"
                    title = json.dumps(dict(node), indent=2, ensure_ascii=False)
                    # choose display text property (title, name, id preference)
                    display = dict(node).get('name') or dict(node).get('title') or dict(node).get('id') or label_text
                    nodes[nid] = {"id": nid, "label": label_text, "title": title, "display": display, "labels": labels}
                if r:
                    try:
                        rtype = r.type
                    except Exception:
                        rtype = "RELATED_TO"
                    rels.append({"start": r.start_node.element_id, "end": r.end_node.element_id, "type": rtype, "props": dict(r)})
    finally:
        driver.close()

    net = Network(height="800px", width="100%", cdn_resources='remote', directed=True)
    # small layout tuning
    net.force_atlas_2based()

    # color mapping by label (simple)
    color_map = {}
    colors = ["#8dd3c7", "#ffffb3", "#bebada", "#fb8072", "#80b1d3", "#fdb462", "#b3de69"]
    ci = 0
    for node_id, data in nodes.items():
        label = data["label"]
        if label not in color_map:
            color_map[label] = colors[ci % len(colors)]
            ci += 1
        net.add_node(node_id, label=data["display"], title=data["title"], color=color_map[label], shape="dot", size=25)

    for re in rels:
        net.add_edge(re["start"], re["end"], title=re["type"], label=re["type"])

    # write to temp file and return HTML
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".html")
    net.write_html(tmp.name)
    tmp.close()
    with open(tmp.name, "r", encoding="utf-8") as fh:
        html = fh.read()
    return html


# ---------------------------
# Flask endpoints
# ---------------------------

@app.route("/convert_data", methods=["POST"])
def convert_data_handler():
    """
    Expected payload:
    {
      "excel_data": [["col1","col2",...], ["r1c1","r1c2"...], ...],
      "credentials": {"uri": "...", "user": "...", "password": "..."}
    }
    """
    try:
        payload = request.get_json(force=True)
        excel_rows = payload.get("excel_data")
        credentials = payload.get("credentials", {})
        if not excel_rows or len(excel_rows) < 2:
            return jsonify({"error": "Invalid excel_data: need header + at least one row"}), 400

        # Build DataFrame
        headers = excel_rows[0]
        rows = excel_rows[1:]
        df = pd.DataFrame(rows, columns=headers)

        # Try AI first
        ai_commands = call_ai_for_schema(df, max_retries=1)
        if not ai_commands:
            print("AI failed or returned unusable output — falling back to deterministic heuristic.")
            ai_commands = infer_schema_heuristic(df)

        if not ai_commands:
            return jsonify({"error": "Unable to generate Cypher commands."}), 500

        # optional: create basic constraints if we can guess some id columns
        # (danger: be conservative)
        # e.g., if header contains 'id' use that as unique for inferred labels
        labels_and_keys = []
        for col in df.columns:
            if "id" in col.lower():
                # guess label name from column prefix
                label_guess = "".join([p.capitalize() for p in col.split("_") if p.lower() != "id"]) or "Entity"
                labels_and_keys.append((label_guess, col))
        if labels_and_keys:
            try:
                ensure_constraints(credentials.get("uri", NEO4J_URI),
                                   credentials.get("user", NEO4J_USER),
                                   credentials.get("password", NEO4J_PASSWORD),
                                   labels_and_keys)
            except Exception as e:
                print("Constraint attempt failed (non-fatal):", e)

        # Load into Neo4j
        load_to_neo4j(ai_commands, df, credentials)

        return jsonify({"message": "Data converted and loaded."}), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/get_visualization", methods=["GET"])
def get_visualization():
    try:
        html = visualize_graph_html(
            uri=os.getenv("NEO4J_URI", NEO4J_URI),
            user=os.getenv("NEO4J_USER", NEO4J_USER),
            password=os.getenv("NEO4J_PASSWORD", NEO4J_PASSWORD),
            limit=int(request.args.get("limit", 250))
        )
        return html
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------
# Run server
# ---------------------------
if __name__ == "__main__":
    # debug True for development; set debug=False in production
    app.run(host="0.0.0.0", port=5000, debug=True)
