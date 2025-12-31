import pandas as pd
from neo4j import GraphDatabase
from pyvis.network import Network
import requests
import json
import os
import webbrowser

# --- Configuration ---
NEO4J_URI = os.getenv("NEO4J_URI", "YOUR_NEO4J_URI_HERE")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "YOUT_PASSWORD_HERE")

AI_API_URL = os.getenv("AI_API_URL", "YOUR_AI_API_URL_HERE")
AI_API_KEY = os.getenv("AI_API_KEY", "YOUR_AI_API_KEY_HERE")


def read_data_file(file_path: str) -> pd.DataFrame:
    """Reads data from Excel or CSV into a DataFrame."""
    print(f"Reading data from {file_path}...")
    try:
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith('.xlsx'):
            df = pd.read_excel(file_path)
        else:
            print(f"Error: Unsupported file type for {file_path}.")
            return None
        print("Data loaded successfully.")
        return df
    except FileNotFoundError:
        print(f"Error: File {file_path} not found.")
    except Exception as e:
        print(f"Error reading file: {e}")
    return None


def ai_generate_graph_schema(df: pd.DataFrame) -> list:
    """Calls AI to generate Cypher commands from DataFrame."""
    if not AI_API_KEY or AI_API_KEY.startswith("AIzaSyC_") is False:
        print("AI_API_KEY is missing or invalid. Returning sample commands.")
        return [
            {"query": 'CREATE (p:Person {name: $name})', "params": {"name": "Alice"}},
            {"query": 'CREATE (c:Company {name: $name})', "params": {"name": "Neo4j"}},
            {"query": 'MATCH (p:Person {name: $pname}), (c:Company {name: $cname}) CREATE (p)-[:WORKS_AT]->(c)', "params": {"pname": "Alice", "cname": "Neo4j"}}
        ]

    print("Contacting AI service...")
    prompt = (
        "Based on the following tabular data, generate a list of parameterized Neo4j Cypher queries "
    "to create a rich, readable, and well-connected graph database. The goal is to infer a schema "
    "that makes relationships and connections between entities explicit and easy to query.\n\n"
    "**Key Guidelines:**\n"
    "1. **Identify Entities:** Infer distinct entities from the data as separate nodes. A good heuristic is that any column that can have multiple values per row (like a list of actors or genres) or a limited, recurring set of values (like a year or a location) should be its own node. Examples: 'Movie', 'Person', 'Genre', 'Location'.\n"
    "2. **Use MERGE:** Always use `MERGE` to create nodes and relationships to prevent duplicate data entry.\n"
    "3. **Model Explicit Relationships:** Create relationships between nodes. The relationship type should be a descriptive, uppercase verb with underscores (e.g., `:ACTED_IN`, `:DIRECTED_BY`, `:BOUGHT`).\n"
    "4. **Add Relationship Properties:** If the relationship has a specific context, add properties to it. For example, a `[:ACTED_IN]` relationship could have a `{role: 'character_name'}` property if the data supports it.\n"
    "5. **Chain for Readability:** Structure the queries in a logical flow. Use the `WITH` clause to pass variables between query parts. This makes complex multi-step commands clear and easy to read. For example, first merge the main node, then use `WITH` to merge and connect related nodes.\n"
    "6. **Parameterize Queries:** All queries must be fully parameterized with `$paramName` placeholders. The JSON output must contain a 'params' dictionary with matching key-value pairs for each query.\n\n"
    f"**Sample Data:**\n{df.head().to_string()}"

)



    headers = {'Content-Type': 'application/json'}
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    full_api_url = f"{AI_API_URL}?key={AI_API_KEY}"

    try:
        response = requests.post(full_api_url, headers=headers, data=json.dumps(payload))
        response.raise_for_status()
        result = response.json()

        # Extract text safely
        content_text = (
            result.get('candidates', [{}])[0]
            .get('content', {})
            .get('parts', [{}])[0]
            .get('text', '[]')
        )

        cleaned_text = content_text.strip().replace("```json", "").replace("```", "")

        try:
            cypher_commands = json.loads(cleaned_text)
        except json.JSONDecodeError as e:
            print("JSON parsing failed. Raw AI output:")
            print(cleaned_text)
            return []

        print("AI schema generation successful.")
        return cypher_commands

    except Exception as e:
        print(f"Error contacting AI service: {e}")
        return []


def load_to_neo4j(cypher_commands: list, df: pd.DataFrame):
    """Executes Cypher commands in Neo4j."""
    print(f"Connecting to Neo4j at {NEO4J_URI}...")
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        with driver.session(database="neo4j") as session:
            print(f"Executing {len(cypher_commands)} commands...")
            for i, cmd_obj in enumerate(cypher_commands):
                query = cmd_obj.get('query')
                params = cmd_obj.get('params', {})

                if not isinstance(query, str) or not query.strip():
                    print(f"Skipping command {i+1}: Invalid query.")
                    continue

                print(f"Running command {i+1}: {query}")
                session.run(query, **params)
        driver.close()
        print("Data successfully loaded into Neo4j.")
        return df.fillna('')
    except Exception as e:
        print(f"Neo4j loading error: {e}")
        return df


def visualize_graph():
    """Fetches Neo4j data and creates PyVis HTML visualization."""
    print("Fetching graph data...")
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        with driver.session(database="neo4j") as session:
            results = session.run("MATCH (n)-[r]->(m) RETURN n, r, m LIMIT 100")
            nodes, rels = {}, []

            for record in results:
                for node_key in ['n', 'm']:
                    node = record[node_key]
                    nodes[node.element_id] = {
                        "id": node.element_id,
                        "label": list(node.labels)[0],
                        "title": str(dict(node))
                    }
                if record['r']:
                    rels.append({
                        "start": record['r'].start_node.element_id,
                        "end": record['r'].end_node.element_id,
                        "type": type(record['r']).__name__
                    })

        net = Network(height="750px", width="100%", cdn_resources='remote')
        for node_id, node_data in nodes.items():
            net.add_node(node_data['id'], label=node_data['label'], title=node_data['title'])
        for rel_data in rels:
            net.add_edge(rel_data['start'], rel_data['end'], label=rel_data['type'])

        output_filename = "graph_visualization.html"
        net.write_html(output_filename)
        print(f"Graph visualization saved to {output_filename}")
        webbrowser.open(output_filename)


    except Exception as e:
        print(f"Visualization error: {e}")


if __name__ == "__main__":
    data_file = r"C:\Users\ashut\Desktop\Anurimaa\Projects\neo4j\imdb_top_1000.csv"
    df = read_data_file(data_file)

    if df is not None:
        suggested_commands = ai_generate_graph_schema(df)

        if suggested_commands:
            print("\n--- AI Suggested Cypher Commands ---")
            for i, cmd in enumerate(suggested_commands):
                print(f"{i+1}: {cmd}")
            print("------------------------------------")

            if input("Execute these commands? (yes/no): ").lower() == 'yes':
                load_to_neo4j(suggested_commands, df)
                visualize_graph()
            else:
                print("Execution cancelled.")
