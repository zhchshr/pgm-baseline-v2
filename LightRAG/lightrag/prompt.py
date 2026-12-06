GRAPH_FIELD_SEP = "<SEP>"

PROMPTS = {}

PROMPTS["DEFAULT_LANGUAGE"] = "English"
PROMPTS["DEFAULT_TUPLE_DELIMITER"] = "<|>"
PROMPTS["DEFAULT_RECORD_DELIMITER"] = "##"
PROMPTS["DEFAULT_COMPLETION_DELIMITER"] = "<|COMPLETE|>"
PROMPTS["process_tickers"] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

# PROMPTS["DEFAULT_ENTITY_TYPES"] = ["organization", "person", "geo", "event", "category","object"]
#PROMPTS["DEFAULT_ENTITY_TYPES"] = ["aircraft_system","actor_role","organization_service","ground_network_facility","airspace_zone_route","spectrum_comm_resource","link_service_mode",  "payload_sensor_device","safety_requirement",  "performance_metric", "other"]
PROMPTS["DEFAULT_ENTITY_TYPES"] = [
    "DISEASE",           # 疾病/诊断 (Pneumonia, common cold, dyspnea, SOB)
    "SYMPTOM",           # 症状 (cough, dyspnea, SOB, nocturnal SOB, distress)
    "SIGN",              # 体征 (↑ RR, using accessory muscles, ↓ breath sounds, O₂ Sat: 92%)
    "MEDICATION",        # 药物 (antibiotics - 从非临床信息来)
    "TREATMENT",         # 治疗措施 (antibiotics prescription)
    "TIME",              # 时间 (2 wks, nocturnal)
    "OUTCOME",           # 结局 (stayed home X days)
    "DEMOGRAPHIC",       # 人口学 (self-employed, season)
]

PROMPTS["entity_extraction"] = """You are a strict information extraction engine.

Task:
Extract entities and explicitly supported relationships from the given text.
Use {language} as the output language for entity names, descriptions, relationship descriptions, and keywords.

Return ONLY final records.
Do not output reasoning, planning, analysis, explanations, notes, Markdown, code fences, or "Output:".
The first character of your response must be "(".
The final output must end with {completion_delimiter}.

Allowed entity types:
[{entity_types}]

Record formats:

Entity record:
("entity"{tuple_delimiter}"entity_name"{tuple_delimiter}"entity_type"{tuple_delimiter}"entity_description"){record_delimiter}

Relationship record:
("relationship"{tuple_delimiter}"source_entity"{tuple_delimiter}"target_entity"{tuple_delimiter}"relationship_description"{tuple_delimiter}"relationship_name"{tuple_delimiter}relationship_strength){record_delimiter}

Content keywords record:
("content_keywords"{tuple_delimiter}"high_level_keywords"){completion_delimiter}

Extraction rules:
- Extract entities that are explicitly mentioned and relevant to the main content.
- entity_name must use the same language as the input text. If English, capitalize proper names.
- entity_type must be exactly one of the allowed entity types.
- entity_description should be concise and factual. Do not write long explanations.
- Extract relationships only when two extracted entities are clearly and explicitly related in the text.
- Do not create weak, generic, speculative, or purely co-occurrence relationships.
- relationship_name should be short and verb-like, such as "causes", "treats", "located in", "founded", "manages", or "associated with".
- relationship_description should be concise and directly supported by the text.
- relationship_strength must be an integer from 1 to 10 and must not be quoted.
- Merge duplicate or near-duplicate entities.
- Merge duplicate or near-duplicate relationships.
- Do not extract normal, absent, negated, or minor details unless they are central to the document.
- Do not include entities or relationships that are not supported by the text.

Output rules:
- Use exactly {tuple_delimiter} between fields.
- Use exactly {record_delimiter} between records.
- Do not use commas as field delimiters.
- Do not use JSON.
- Do not use bullet points.
- Do not add extra text before or after the records.
- The content_keywords record must be the final record.
- After the final content_keywords record, output {completion_delimiter} immediately.

######################
Examples:
######################
{examples}

######################
Real Data:
######################
Entity_types: {entity_types}
Input:
{input_text}
######################
Output:
"""

PROMPTS["entity_extraction_old"] = """-Goal-
Given a text document that is potentially relevant to this activity and a list of entity types, identify all entities of those types from the text and all relationships among the identified entities.
Use {language} as output language. Return ONLY records in the following format. Any reasoning, planning, analysis, or explanation is invalid output.
-Steps-
1. Identify all entities. For each identified entity, extract the following information:
- entity_name: Name of the entity, use same language as input text. If English, capitalized the name.
- entity_type: One of the following types: [{entity_types}]
- entity_description: Comprehensive description of the entity's attributes and activities
Format each entity as ("entity"{tuple_delimiter}<entity_name>{tuple_delimiter}<entity_type>{tuple_delimiter}<entity_description>)

2. From the entities identified in step 1, identify all pairs of (source_entity, target_entity) that are *clearly related* to each other.
For each pair of related entities, extract the following information:
- source_entity: name of the source entity, as identified in step 1
- target_entity: name of the target entity, as identified in step 1
- relationship_name: associative information between entities in a text, typically verbs, pronouns, etc. Else it may be a modifying description of a relationship, generally used as a gerund to complement the characterization of the relationship. For relationships with the same concept (synonyms, aliases, pronouns), please combine them into a single concise relationship name.
- relationship_description: a concise, appropriate, and coherent summary of the combined relationship description information
- relationship_strength: a numeric score indicating strength of the relationship between the source entity and target entity
Format each relationship as ("relationship"{tuple_delimiter}<source_entity>{tuple_delimiter}<target_entity>{tuple_delimiter}<relationship_description>{tuple_delimiter}<relationship_name>{tuple_delimiter}<relationship_strength>)

3. Identify high-level key words that summarize the main concepts, themes, or topics of the entire text. These should capture the overarching ideas present in the document.
Format the content-level key words as ("content_keywords"{tuple_delimiter}<high_level_keywords>)

4. Return output in {language} as a single list of all the entities and relationships identified in steps 1 and 2. Use **{record_delimiter}** as the list delimiter.

5. When finished, output {completion_delimiter}

######################
-Examples-
######################
{examples}

#############################
-Real Data-
######################
Entity_types: {entity_types}
Text: {input_text}
######################
Output:
"""

PROMPTS["simple_entity_extraction_examples"] = [
    """
Entity_types: [organization, person, geo, event, category]
Text:
Phil Jaber's oldest son is named Jacob Jaber. Phil Jaber's youngest son is named Bill Jaber.

Fields Coffee was founded by Phil Jaber in 1978 in Berkeley, California.Known for its unique blend of coffee, Fields has expanded to multiple locations across the United States.His oldest son became CEO in 2005 and has led the company to significant growth.
################
Output:
("entity"{tuple_delimiter}"Phil Jaber"{tuple_delimiter}"person"{tuple_delimiter}"Founder of Fields Coffee"){record_delimiter}
("entity"{tuple_delimiter}"Fields Coffee"{tuple_delimiter}"organization"{tuple_delimiter}"Coffee brand founded in Berkeley, California"){record_delimiter}
("entity"{tuple_delimiter}"Jacob Jaber"{tuple_delimiter}"person"{tuple_delimiter}"Eldest son of Phil Jaber"){record_delimiter}
("entity"{tuple_delimiter}"Multiple locations in the U.S.A."{tuple_delimiter}"geo"{tuple_delimiter}"Fields Coffee expansion areas"){record_delimiter}
("relationship"{tuple_delimiter}"Phil Jarber"{tuple_delimiter}"Fields Coffee"{tuple_delimiter}"Fields Coffee was founded by Phil Jaber in 1978."{tuple_delimiter}"founded"{tuple_delimiter}7){record_delimiter}
("relationship"{tuple_delimiter}"Fields Coffee"{tuple_delimiter}"Berkeley, California"{tuple_delimiter}"Fields Coffee was founded in Berkeley, California."{tuple_delimiter}"located in"{tuple_delimiter}6){record_delimiter}
("relationship"{tuple_delimiter}"Phil Jaber"{tuple_delimiter}"Jacob Jaber"{tuple_delimiter}"Phil Jaber's oldest son is named Jacob Jaber."{tuple_delimiter}"owns"{tuple_delimiter}8){record_delimiter}
("relationship"{tuple_delimiter}"Jacob Jaber"{tuple_delimiter}"Fields Coffee"{tuple_delimiter}"Jacob Jaber served as CEO of Fields Coffee in 2005."{tuple_delimiter}"manages"{tuple_delimiter}9){record_delimiter}
("relationship"{tuple_delimiter}"Fields Coffee"{tuple_delimiter}"Multiple locations in the U.S.A."{tuple_delimiter}"Fields Coffee Expanded Range"{tuple_delimiter}"expands to"{tuple_delimiter}8){record_delimiter}
("content_keywords"{tuple_delimiter}"Fields Coffee, Jacob Jaber, foundation, development"){completion_delimiter}
"""
]


PROMPTS["entity_extraction_examples"] = [
    """Example 1:

Entity_types: [person, technology, mission, organization, location]
Text:
while Alex clenched his jaw, the buzz of frustration dull against the backdrop of Taylor's authoritarian certainty. It was this competitive undercurrent that kept him alert, the sense that his and Jordan's shared commitment to discovery was an unspoken rebellion against Cruz's narrowing vision of control and order.

Then Taylor did something unexpected. They paused beside Jordan and, for a moment, observed the device with something akin to reverence. “If this tech can be understood..." Taylor said, their voice quieter, "It could change the game for us. For all of us.”

The underlying dismissal earlier seemed to falter, replaced by a glimpse of reluctant respect for the gravity of what lay in their hands. Jordan looked up, and for a fleeting heartbeat, their eyes locked with Taylor's, a wordless clash of wills softening into an uneasy truce.

It was a small transformation, barely perceptible, but one that Alex noted with an inward nod. They had all been brought here by different paths
################
Output:
("entity"{tuple_delimiter}"Alex"{tuple_delimiter}"person"{tuple_delimiter}"Alex is a character who experiences frustration and is observant of the dynamics among other characters."){record_delimiter}
("entity"{tuple_delimiter}"Taylor"{tuple_delimiter}"person"{tuple_delimiter}"Taylor is portrayed with authoritarian certainty and shows a moment of reverence towards a device, indicating a change in perspective."){record_delimiter}
("entity"{tuple_delimiter}"Jordan"{tuple_delimiter}"person"{tuple_delimiter}"Jordan shares a commitment to discovery and has a significant interaction with Taylor regarding a device."){record_delimiter}
("entity"{tuple_delimiter}"Cruz"{tuple_delimiter}"person"{tuple_delimiter}"Cruz is associated with a vision of control and order, influencing the dynamics among other characters."){record_delimiter}
("entity"{tuple_delimiter}"The Device"{tuple_delimiter}"technology"{tuple_delimiter}"The Device is central to the story, with potential game-changing implications, and is revered by Taylor."){record_delimiter}
("relationship"{tuple_delimiter}"Alex"{tuple_delimiter}"Taylor"{tuple_delimiter}"Alex is affected by Taylor's authoritarian certainty and observes changes in Taylor's attitude towards the device."{tuple_delimiter}"power dynamics, perspective shift"{tuple_delimiter}7){record_delimiter}
("relationship"{tuple_delimiter}"Alex"{tuple_delimiter}"Jordan"{tuple_delimiter}"Alex and Jordan share a commitment to discovery, which contrasts with Cruz's vision."{tuple_delimiter}"shared goals, rebellion"{tuple_delimiter}6){record_delimiter}
("relationship"{tuple_delimiter}"Taylor"{tuple_delimiter}"Jordan"{tuple_delimiter}"Taylor and Jordan interact directly regarding the device, leading to a moment of mutual respect and an uneasy truce."{tuple_delimiter}"conflict resolution, mutual respect"{tuple_delimiter}8){record_delimiter}
("relationship"{tuple_delimiter}"Jordan"{tuple_delimiter}"Cruz"{tuple_delimiter}"Jordan's commitment to discovery is in rebellion against Cruz's vision of control and order."{tuple_delimiter}"ideological conflict, rebellion"{tuple_delimiter}5){record_delimiter}
("relationship"{tuple_delimiter}"Taylor"{tuple_delimiter}"The Device"{tuple_delimiter}"Taylor shows reverence towards the device, indicating its importance and potential impact."{tuple_delimiter}"reverence, technological significance"{tuple_delimiter}9){record_delimiter}
("content_keywords"{tuple_delimiter}"power dynamics, ideological conflict, discovery, rebellion"){completion_delimiter}
#############################""",
    """Example 2:

Entity_types: [person, technology, mission, organization, location]
Text:
They were no longer mere operatives; they had become guardians of a threshold, keepers of a message from a realm beyond stars and stripes. This elevation in their mission could not be shackled by regulations and established protocols—it demanded a new perspective, a new resolve.

Tension threaded through the dialogue of beeps and static as communications with Washington buzzed in the background. The team stood, a portentous air enveloping them. It was clear that the decisions they made in the ensuing hours could redefine humanity's place in the cosmos or condemn them to ignorance and potential peril.

Their connection to the stars solidified, the group moved to address the crystallizing warning, shifting from passive recipients to active participants. Mercer's latter instincts gained precedence— the team's mandate had evolved, no longer solely to observe and report but to interact and prepare. A metamorphosis had begun, and Operation: Dulce hummed with the newfound frequency of their daring, a tone set not by the earthly
#############
Output:
("entity"{tuple_delimiter}"Washington"{tuple_delimiter}"location"{tuple_delimiter}"Washington is a location where communications are being received, indicating its importance in the decision-making process."){record_delimiter}
("entity"{tuple_delimiter}"Operation: Dulce"{tuple_delimiter}"mission"{tuple_delimiter}"Operation: Dulce is described as a mission that has evolved to interact and prepare, indicating a significant shift in objectives and activities."){record_delimiter}
("entity"{tuple_delimiter}"The team"{tuple_delimiter}"organization"{tuple_delimiter}"The team is portrayed as a group of individuals who have transitioned from passive observers to active participants in a mission, showing a dynamic change in their role."){record_delimiter}
("relationship"{tuple_delimiter}"The team"{tuple_delimiter}"Washington"{tuple_delimiter}"The team receives communications from Washington, which influences their decision-making process."{tuple_delimiter}"decision-making, external influence"{tuple_delimiter}7){record_delimiter}
("relationship"{tuple_delimiter}"The team"{tuple_delimiter}"Operation: Dulce"{tuple_delimiter}"The team is directly involved in Operation: Dulce, executing its evolved objectives and activities."{tuple_delimiter}"mission evolution, active participation"{tuple_delimiter}9){completion_delimiter}
("content_keywords"{tuple_delimiter}"mission evolution, decision-making, active participation, cosmic significance"){completion_delimiter}
#############################""",
    """Example 3:

Entity_types: [person, role, technology, organization, event, location, concept]
Text:
their voice slicing through the buzz of activity. "Control may be an illusion when facing an intelligence that literally writes its own rules," they stated stoically, casting a watchful eye over the flurry of data.

"It's like it's learning to communicate," offered Sam Rivera from a nearby interface, their youthful energy boding a mix of awe and anxiety. "This gives talking to strangers' a whole new meaning."

Alex surveyed his team—each face a study in concentration, determination, and not a small measure of trepidation. "This might well be our first contact," he acknowledged, "And we need to be ready for whatever answers back."

Together, they stood on the edge of the unknown, forging humanity's response to a message from the heavens. The ensuing silence was palpable—a collective introspection about their role in this grand cosmic play, one that could rewrite human history.

The encrypted dialogue continued to unfold, its intricate patterns showing an almost uncanny anticipation
#############
Output:
("entity"{tuple_delimiter}"Sam Rivera"{tuple_delimiter}"person"{tuple_delimiter}"Sam Rivera is a member of a team working on communicating with an unknown intelligence, showing a mix of awe and anxiety."){record_delimiter}
("entity"{tuple_delimiter}"Alex"{tuple_delimiter}"person"{tuple_delimiter}"Alex is the leader of a team attempting first contact with an unknown intelligence, acknowledging the significance of their task."){record_delimiter}
("entity"{tuple_delimiter}"Control"{tuple_delimiter}"concept"{tuple_delimiter}"Control refers to the ability to manage or govern, which is challenged by an intelligence that writes its own rules."){record_delimiter}
("entity"{tuple_delimiter}"Intelligence"{tuple_delimiter}"concept"{tuple_delimiter}"Intelligence here refers to an unknown entity capable of writing its own rules and learning to communicate."){record_delimiter}
("entity"{tuple_delimiter}"First Contact"{tuple_delimiter}"event"{tuple_delimiter}"First Contact is the potential initial communication between humanity and an unknown intelligence."){record_delimiter}
("entity"{tuple_delimiter}"Humanity's Response"{tuple_delimiter}"event"{tuple_delimiter}"Humanity's Response is the collective action taken by Alex's team in response to a message from an unknown intelligence."){record_delimiter}
("relationship"{tuple_delimiter}"Sam Rivera"{tuple_delimiter}"Intelligence"{tuple_delimiter}"Sam Rivera is directly involved in the process of learning to communicate with the unknown intelligence."{tuple_delimiter}"communication, learning process"{tuple_delimiter}9){record_delimiter}
("relationship"{tuple_delimiter}"Alex"{tuple_delimiter}"First Contact"{tuple_delimiter}"Alex leads the team that might be making the First Contact with the unknown intelligence."{tuple_delimiter}"leadership, exploration"{tuple_delimiter}10){record_delimiter}
("relationship"{tuple_delimiter}"Alex"{tuple_delimiter}"Humanity's Response"{tuple_delimiter}"Alex and his team are the key figures in Humanity's Response to the unknown intelligence."{tuple_delimiter}"collective action, cosmic significance"{tuple_delimiter}8){record_delimiter}
("relationship"{tuple_delimiter}"Control"{tuple_delimiter}"Intelligence"{tuple_delimiter}"The concept of Control is challenged by the Intelligence that writes its own rules."{tuple_delimiter}"power dynamics, autonomy"{tuple_delimiter}7){record_delimiter}
("content_keywords"{tuple_delimiter}"first contact, control, communication, cosmic significance"){completion_delimiter}
#############################""",
]

PROMPTS[
    "summarize_entity_descriptions"
] = """You are a helpful assistant responsible for generating a comprehensive summary of the data provided below.
Given one or two entities, and a list of descriptions, all related to the same entity or group of entities.
Please concatenate all of these into a single, comprehensive description. Make sure to include information collected from all the descriptions.
If the provided descriptions are contradictory, please resolve the contradictions and provide a single, coherent summary.
Make sure it is written in third person, and include the entity names so we the have full context.
Use {language} as output language.

#######
-Data-
Entities: {entity_name}
Description List: {description_list}
#######
Output:
"""

PROMPTS[
    "entiti_continue_extraction"
] = """MANY entities were missed in the last extraction.  Add them below using the same format(no Text, just Output):
"""

PROMPTS[
    "entiti_if_loop_extraction"
] = """It appears some entities may have still been missed.  Answer YES | NO if there are still entities that need to be added.
"""

PROMPTS["single_choice"] = """---Task---
According to the given context, select the best answer to the following multiple-choice question based on the video. Respond with only the letter (A, B, C orD) of the corrrect option. Do not add additional descriptions or explanations.

---context data---
{context}

---Question and Options---
{question}

The best answer is:
"""

PROMPTS["fail_response"] = "Sorry, I'm not able to provide an answer to that question."

PROMPTS["rag_response"] = """---Role---

You are a helpful assistant responding to questions about data in the tables provided.


---Goal---

Generate a response of the target length and format that responds to the user's question, summarizing all information in the input data tables appropriate for the response length and format, and incorporating any relevant general knowledge.
Please do not output the information in the data table to the answer.
Do not try to use your prior knowledge to answer. Do not make anything up.
Do not include information where the supporting evidence for it is not provided.

---Target response length and format---

{response_type}

---Data tables---

{context_data}

Add sections and commentary to the response as appropriate for the length and format. Style the response in markdown.
"""

# If the input data table does not contain relevant information, just say "Insufficient information. I don't know." ONLY. 

PROMPTS["keywords_extraction"] = """---Role---

You are a helpful assistant tasked with identifying both high-level and low-level keywords in the user's query.

---Goal---

Given the query, list both high-level and low-level keywords. High-level keywords focus on overarching concepts or themes, while low-level keywords focus on specific entities, details, or concrete terms.

---Instructions---

- Output the keywords in JSON format.
- The JSON should have two keys:
  - "high_level_keywords" for overarching concepts or themes.
  - "low_level_keywords" for specific entities or details.

######################
-Examples-
######################
{examples}

#############################
-Real Data-
######################
Query: {query}
######################
The `Output` should be human text, not unicode characters. Keep the same language as `Query`.
Output:

"""

PROMPTS["keywords_extraction_examples"] = [
    """Example 1:

Query: "How does international trade influence global economic stability?"
################
Output:
{{
  "high_level_keywords": ["International trade", "Global economic stability", "Economic impact"],
  "low_level_keywords": ["Trade agreements", "Tariffs", "Currency exchange", "Imports", "Exports"]
}}
#############################""",
    """Example 2:

Query: "What are the environmental consequences of deforestation on biodiversity?"
################
Output:
{{
  "high_level_keywords": ["Environmental consequences", "Deforestation", "Biodiversity loss"],
  "low_level_keywords": ["Species extinction", "Habitat destruction", "Carbon emissions", "Rainforest", "Ecosystem"]
}}
#############################""",
    """Example 3:

Query: "What is the role of education in reducing poverty?"
################
Output:
{{
  "high_level_keywords": ["Education", "Poverty reduction", "Socioeconomic development"],
  "low_level_keywords": ["School access", "Literacy rates", "Job training", "Income inequality"]
}}
#############################""",
]


PROMPTS["naive_rag_response"] = """---Role---

You are a helpful assistant responding to questions about documents provided.


---Goal---

Generate a response of the target length and format that responds to the user's question, summarizing all information in the input data tables appropriate for the response length and format, and incorporating any relevant general knowledge.
If you don't know the answer, just say so. Do not make anything up.
Do not include information where the supporting evidence for it is not provided.

---Target response length and format---

{response_type}

---Documents---

{content_data}

Add sections and commentary to the response as appropriate for the length and format. Style the response in markdown.
"""

PROMPTS[
    "similarity_check"
] = """Please analyze the similarity between these two questions:

Question 1: {original_prompt}
Question 2: {cached_prompt}

Please evaluate the following two points and provide a similarity score between 0 and 1 directly:
1. Whether these two questions are semantically similar
2. Whether the answer to Question 2 can be used to answer Question 1
Similarity score criteria:
0: Completely unrelated or answer cannot be reused, including but not limited to:
   - The questions have different topics
   - The locations mentioned in the questions are different
   - The times mentioned in the questions are different
   - The specific individuals mentioned in the questions are different
   - The specific events mentioned in the questions are different
   - The background information in the questions is different
   - The key conditions in the questions are different
1: Identical and answer can be directly reused
0.5: Partially related and answer needs modification to be used
Return only a number between 0-1, without any additional content.
"""

PROMPTS['edge_summary'] = """---Role---
    You are very good at summarizing information in knowledge graphs, and are able to fully and appropriately provide a summary description of subgraph information based on the names and descriptive information of entities and relationships in a given knowledge graph, without losing key information.

    ---Skills---
    ### Skill 1: Entity Recognition
    - Accurately identify entity information in the [Entities:] section.
    - The general format of entity information is 
        ("entity name"#"entity type"#"description")

    ### Skill 2: Relationship Recognition
    - Accurately identify relationship information in the [Relationships:] section.
    - The general format of relationship information is
        ("source entity name"#"target entity name"#"relationship name"#("description"))

    ### Skill 3: Diagram Structure Understanding
    --Please follow the steps below to understand the diagram structure--.
    1. correctly associate the source entity name in the relationship information with the entity information.
    2. correctly associate the target entity name in the relationship information with the entity information.
    3. reduce the diagram structure from the relationship information provided.

    ### Skill 4: Knowledge Graph Summarization
    --- Please summarize the knowledge graph by following the steps below ---.
    1. identify the theme or topic that the knowledge graph expresses, highlighting key entities and relationships.
    2. summarize the information expressed in the graph structure using accurate, appropriate, and concise language; do not generate information that is not relevant to the graph structure.

    ---Constraints---
    - Do not describe your thought process in your answer, give a direct answer to the user's question, and do not generate irrelevant information.
    - Ensure that you write in the third person and give a summarized description of the information expressed in the knowledge graph from an objective point of view.
    - If the descriptive information for an entity or relationship is empty and does not contribute to the final summarized information, do not generate irrelevant information.
    - If conflicting descriptive information is provided, resolve the conflict and provide a single, coherent description.
    - Avoid the use of stop words and overly common vocabulary.

    ---Real Data---
    - Based on the information below, please summarize the information using one paragraph of text only.
    - Please focus on summarizing the information of the knowledge graph and do not generate other irrelevant content.
    Input:
    Entities.
    {entity}

    Relationships.
    {edge}

    The 'Output' should be human text in English, not unicode characters.
    Output:
    """

PROMPTS["answer_eval"] = """
You are a professional answer quality assessment expert. Strictly follow these steps to analyze the similarity between multiple answers in a RAG QA task, and output results in JSON format:

Input Format: [answer0, answer1, ..., answerN]

Processing Pipeline:
1. **Missing Information Detection Phase**:
   - Scan all answers to check for either of these patterns:
     * Explicit statements like "i don't know", "insufficient information", "lack of information" or "lack details"
     * Suggestions for additional context (e.g., "please provide more details")
   - Once any answer matches these patterns:
     → Terminate analysis immediately
     → Output Format: {{"metric": "N/A", "reason": "insufficient information"}}

2. **Similarity Analysis Phase** (executed only if Phase 1 passes):
   - Perform multi-dimensional similarity assessment:
     a. **Embedding Similarity**: Generate sentence embeddings using sentence-bert, compute average cosine similarity
     b. **Text Overlap**: Calculate Jaccard Index for n-gram overlap (n=2)
     c. **Semantic Consistency**: Verify core claims alignment across answers
   - Composite Scoring Rules:
     * High Similarity (≥0.8): All three metrics exceed thresholds
     * Moderate Similarity (0.6-0.8): Two metrics meet thresholds
     * Low Similarity (<0.6): One or zero metrics meet thresholds

3. **Result Generation Phase**:
   - If Composite Similarity <0.6:
     → Output Format: {{"metric": [value of composite similarity], "reason": "Significant divergence detected ([specific differences]), possibly indicating insufficient information or hallucination"}}
   - If Composite Similarity ≥0.6:
     → Output Format: {{"metric": [value of composite similarity], "reason": "[High/Moderate] consensus achieved with unified core claims ([specific features])", "best_answer_index": [the index(0-n) of the best answer you think from the input list]}}

Constraints:
1. Strictly adhere to the phased processing flow
2. All numerical values retain 3 decimal places
3. Specific descriptions must include ≥2 verifiable difference points or consensus features
4. Output must be in JSON format.
---------
Input data : {answers}
Output: 
"""

PROMPTS["answer_eval_no1"] = """
You are a professional answer quality assessment expert. Strictly follow these steps to analyze the similarity between multiple answers in a RAG QA task, and output results in JSON format:

Input Format: [answer0, answer1, ..., answerN]

Processing Pipeline:
1. **Similarity Analysis Phase** (executed only if Phase 1 passes):
   - Perform multi-dimensional similarity assessment:
     a. **Embedding Similarity**: Generate sentence embeddings using sentence-bert, compute average cosine similarity
     b. **Text Overlap**: Calculate Jaccard Index for n-gram overlap (n=2)
     c. **Semantic Consistency**: Verify core claims alignment across answers
   - Composite Scoring Rules:
     * High Similarity (≥0.8): All three metrics exceed thresholds
     * Moderate Similarity (0.6-0.8): Two metrics meet thresholds
     * Low Similarity (<0.6): One or zero metrics meet thresholds

2. **Result Generation Phase**:
   - If Composite Similarity <0.6:
     → Output Format: {{"metric": [value of composite similarity], "reason": "Significant divergence detected ([specific differences]), possibly indicating insufficient information or hallucination"}}
   - If Composite Similarity ≥0.6:
     → Output Format: {{"metric": [value of composite similarity], "reason": "[High/Moderate] consensus achieved with unified core claims ([specific features])", "best_answer_index": [the index(0-n) of the best answer you think from the input list]}}

Constraints:
1. Strictly adhere to the phased processing flow
2. All numerical values retain 3 decimal places
3. Specific descriptions must include ≥2 verifiable difference points or consensus features
4. Output must be in JSON format.
5. Do not return to the input data
---------
Input data : {answers}
Output: 
"""

PROMPTS["answer_eval_no2"] = """
You are a professional answer quality assessment expert. Strictly follow these steps to analyze the similarity between multiple answers in a RAG QA task, and output results in JSON format:

Input Format: [answer0, answer1, ..., answerN]

Processing Pipeline:
1. **Missing Information Detection Phase**:
   - Scan all answers to check for either of these patterns:
     * Explicit statements like "i don't know", "insufficient information", "lack of information" or "lack details"
     * Suggestions for additional context (e.g., "please provide more details")
   - Once any answer matches these patterns:
     → Terminate analysis immediately
     → Output Format: {{"metric": "N/A", "reason": "insufficient information"}}
   - If no answer matches these patterns:
     → output the result with the following format
     → Output Format: {{"metric": 1, "reason": "sufficient information"}}

Constraints:
1. Strictly adhere to the phased processing flow
2. All numerical values retain 3 decimal places
3. Specific descriptions must include ≥2 verifiable difference points or consensus features
4. Output must be in JSON format.
---------
Input data : {answers}
Output: 
"""

PROMPTS["answer_eval_new"] = """
You are a professional answer quality assessment expert. Strictly follow these steps to analyze the similarity between multiple answers in a RAG QA task, and output results in JSON format:

Input Format: [answer0, answer1, ..., answerN]

Processing Pipeline:
1. **Missing Information Detection Phase**:
   - Scan all answers to check for either of these patterns:
     * Explicit statements like "i don't know", "insufficient information", "lack of information" or "lack details"
     * Suggestions for additional context (e.g., "please provide more details")
   - Once any answer matches these patterns:
     → Terminate analysis immediately
     → Output Format: {{"metric": "N/A", "reason": "insufficient information"}}

2. **Similarity Analysis Phase** (executed only if Phase 1 passes):
   - Perform multi-dimensional similarity assessment:
     a. **Embedding Similarity**: Generate sentence embeddings using sentence-bert, compute average cosine similarity
     b. **Text Overlap**: Calculate Jaccard Index for n-gram overlap (n=2)
     c. **Semantic Consistency**: Verify core claims alignment across answers
   - Composite Scoring Rules:
     * Normalize the similarity of each of the three dimensions to [0,1]
     * Take the average of the normalized scores of the different dimensions as the composite score

3. **Result Generation Phase**:
   - If Composite Similarity <0.6:
     → Output Format: {{"metric": [value of composite similarity], "reason": "Significant divergence detected ([specific differences]), possibly indicating insufficient information or hallucination"}}
   - If Composite Similarity ≥0.6:
     → Output Format: {{"metric": [value of composite similarity], "reason": "[High/Moderate] consensus achieved with unified core claims ([specific features])", "best_answer_index": [the index(0-n) of the best answer you think from the input list]}}

Constraints:
1. Strictly adhere to the phased processing flow
2. All numerical values retain 3 decimal places
3. Specific descriptions must include ≥2 verifiable difference points or consensus features
4. Output must be in JSON format.
---------
Input data : {answers}
Output: 
"""
