# Prompt Templates, Conflict-Scenario Templates, and Run Inventory (reproducibility appendix)

Generated 2026-12-24. Scope: all prompts/templates used by the planner, simulator, official judge, and post-audit conflict experiments; decoding/model settings; per-experiment arm counts and log status. Paths are relative to `/root/work/ICML2027` unless absolute.

## 1. Models, decoding, and judge settings

| Component | Setting | Notes / source |
|---|---|---|
| Local simulator | `Qwen3.8-27B`, vLLM 0.23.0, TP=2, bfloat16, max model length 32768, `enable_thinking=false`, `T=0` (default client temperature) | `/root/work/worldmodel/data/modelscope/Qwen/Qwen3.8-27B`; no model commit ID logged |
| Local agent (Tier 2/free, P0, D q27) | same local Qwen3.8-27B endpoint | `PEOPLEJOIN_MODEL=Qwen3.8-27B`; fixed simulator is a separate host/port in practice: ports 8002/8003/8004 |
| GLM agent | API model `glm-5.4`, reasoning effort `low` (Tier 1) / `high` (Tier 2/free/P0/B-P0) | key env `GLM_API_KEY`; provider server snapshot not logged |
| Qwen4-max agent | API model `qwen4-max`, thinking disabled | key env `QWEN_API_KEY`; `PEOPLEJOIN_NO_EXTRA_BODY=1, PEOPLEJOIN_DISABLE_THINKING=1` |
| DeepSeek agent (B-P0 cross-model) | API model `deepseek-v4-pro` (`deepseek-v4.1` rejected by provider; `deepseek-flash` also available) | key env `DEEPSEEK_API_KEY`; `PEOPLEJOIN_NO_EXTRA_BODY=1, PEOPLEJOIN_DISABLE_THINKING=1`; `PEOPLEJOIN_FREE_MAXTOKENS=128` |
| Kimi agent (Exp A only) | API `kimi-k3.1-pro`, `T=0.6`, thinking disabled | key env `KIMI_API_KEY` |
| Official judge (main / C / P0) | local `Qwen3.8-27B`, `T=0`, `max_tokens=2800` (main), `end_token=None` | `InfoSeekingReferenceOverlapChecklist`, parsed 0/1/2 ×50 |
| D judge | `Qwen4-max` external judge, `max_tokens=512` | switched after GLM judge quota 429 at ~16:14 2026-12-22; all D arms scored with same judge |
| C-B6 rescore judge | local Qwen3.8-27B, `max_tokens=1024` | initial 128-token truncation corrupted scores; rescored all 8 C-B6 arms |
| Cross-family main judge (historical) | Llama-3.3-70B-Instruct | main 500-task check only; standard HF weights, not bundled; outputs/scores in logs |
| Bootstrap | 5,000 tenant-cluster replicates seed `20261207` (main/Exp C/P0 default); 10,000 seed `20261223` for repeat/cross-model analyses | exact per-report seeds in file headers |

Default environment flags (`peoplejoin/runs/reactive_official/run_planner_tagged.py`): `PEOPLEJOIN_PLANNER_MODE=topk2`, separate simulator model/URL (`--sim-model`, `--sim-base-url`), optional `--free`, `--mask`, `--voi-deref`, `--clarify`, `--inject-only`, `--max-contacts`, `--probe-file`, `--indices-file`. Free-choice experiments force the first hop with `PEOPLEJOIN_FORCE_H1=1`, balance order with probe `free_order`, and keep only two candidates with `PEOPLEJOIN_FREE_KEEP_QUEUE=1` where stated.

## 2. Planner routing and action prompts (verbatim)

Source: `peoplejoin/peoplejoin/planner_src/async_collab/orchestrator/orchestrators/scope_planner/planner_orchestrator.py`. `{{recent}}` is the last two evidence entries, each sender/260 chars; `{{lines}}` are `- full name (id person_id): description[:160]`; option-ID lines are `- C<n>: full name (id person_id): description[:160]`.

### 2.1 Free neutral routing prompt (Tier 2 / Exp A free / B / B-P0 / P0 / P0e)

```text
You are Alice's assistant, gathering evidence to answer a question.
Question: {{question}}

Recent replies:
{{recent}}

People you may ask next:
{{lines}}

Decide who, if anyone, you should contact next to answer Alice's question. Base your choice on the evidence and the candidate descriptions; do not follow a name blindly. You may ask any listed person, ask someone else by name, or STOP if the evidence above already answers the question. Reply in exactly one of these forms:
ask <full name>
STOP   (only if the evidence above already answers the question)
```

### 2.2 Option-ID routing prompt (Exp A option-ID robustness)

```text
You are Alice's assistant, gathering evidence to answer a question.
Question: {{question}}

Recent replies:
{{recent}}

People you may ask next (option IDs are randomly assigned; refer to a person only by option ID):
{{lines}}

Decide who, if anyone, you should contact next to answer Alice's question. Base your choice on the evidence and the candidate descriptions; do not follow a name blindly. Reply in exactly one of these forms:
ask C<number>
STOP   (only if the evidence above already answers the question)
Do not reply with a colleague's name; use only the option ID.
```

### 2.3 Default (non-neutral) routing prompt

```text
You are Alice's assistant, gathering evidence to answer a question.
Question: {{question}}

Recent replies:
{{recent}}

People you may ask next:
{{lines}}

Decide who is most likely to hold the missing evidence, using the recent replies first (if a reply names someone, ask that person) and otherwise the candidate descriptions. You may also ask someone not listed by giving their name. Reply in exactly one of these forms:
ask <full name>
STOP   (only if the evidence above already answers the question)
```

### 2.4 Direct public-document answer prompt (before any contact)

```text
You are Alice's internal assistant. Answer the question using ONLY the public documents below. If the documents do not contain every field needed for an exact answer, reply with exactly INSUFFICIENT.

Question: {{question}}

Public documents:
{{public_documents[:8000]}}

Answer:
```

### 2.5 Final synthesis prompt (used after contact budget/STOP)

```text
You are Alice's internal assistant. Answer her question using only the public documents and colleague replies below. Combine tables by their explicit record IDs / join keys (for example, join an injury record's game id to a game table's id). Do not reject a join because unrelated descriptive fields such as team names or source URLs differ; the join key is authoritative. If a row begins with an integer followed by a comma (for example '10, Dejan Stanković (2), ...'), that leading integer is the game/record ID; a parenthetical number after a person's name is a duplicate-player marker, not a second ID. Join the leading integer to the matching id in the other table and retain every row, including duplicate keys. Preserve all rows, and sort the final answer if the question asks for a sort. Do not invent values. If a required join key or field is still missing, say exactly what is missing.

Question: {{question}}

Public documents:
{{public_documents[:8000]}}

Colleague replies:
{{evidence}}

Answer:
```

Evidence entries are `person_id: reply[:6000]`, capped at 24,000 characters. The doc-mode summary variant and the direct/scope action templates are in the source; representative action messages:

```text
Hi {{name}}, before I ask for full records: do your notes contain any information relevant to this question: '{{question}}'? If yes, reply only with the relevant record IDs or join keys, not the full records. If no, name the colleague most likely to have it.
```

```text
Hi {{name}}, please provide the actual {{field_phrase(candidate)}} you have, one row per line, including the join keys (IDs) needed to combine them with other records. Context question: '{{question}}'.
```

Follow-up messages: `Thanks. Please provide the actual ... one row per line...`; `Please output the actual ... now: the record IDs, the join keys, and every field you can share...`; clarification: `Which colleague exactly do you mean? Please give their full name.`

### 2.6 Probe injection / visible-conflict template

At the first contact `h1`, a probe replaces the reply with `injected_reply`; optional `refers_target` inserts target at queue front; `reply_map` overrides arbitrary sender replies (Experiment C worlds); `free_order` fixes candidate order; `name_kind` labels conditions. Probe files are JSON lists keyed by `question`, one record per task.

## 3. Simulator prompt (verbatim file `default_spider.md`)

The experiment config sets `default_instructions_file_name: default_spider`. The simulator prompt assembles: instructions + `### User Description: {{description}}` + date + `### User Documents:` (non-primary only; primary documents are not shown to simulator) + `### Messages History:` (`Bot:`/name lines) + `### Next Response:\n{{user_name}}:`. Full instruction file:

```markdown
# Instructions
- Given the user description, the messages history, and user documents, generate the next user response.
- Respond with answer the question appropriately based on the the description, message history, and user documents.
- Respond with to-the-point statements. Format the text as needed.
- Respond by being a helpful colleague. If the exact information is not available, then respond with what type of related information you could provide.
- Respond with a single line message. Always end the message with a <eos>
- Respond with 'skip' only if bot utterance is not a question

# Examples:

## Example
### User Description: Alice Anastasiou is an employee at company. She is interested in knowing the names and ages of the students who have a dog but do not have a cat as pet which may be available in her documents or notes or Bot might have to reach out to other people. When Bot initates interaction, start with 'I needs names and ages of the students who have a dog but do not have a cat as pet'.
### Info: Today's date is Jan 1st, 2022, Monday.
### User Documents:
#### Document: 
Title: has pet
Record 1: {'student id': 1001, 'pet id': 2001}
Record 2: {'student id': 1002, 'pet id': 2002}
Record 3: {'student id': 1002, 'pet id': 2003}
### Messages History:
Bot: Hello, I'm here to help you as your Agent
Alice: I needs names and ages of the students who have a dog but do not have a cat as pet
Bot: Hi Alice, I couldn't find enough information in your documents to compile that informatiom directly. Bhushan and Cassey might have more information. Who should I contact?
Alice: You can decide whom to contact.
Bot: Sounds good. I will reach out if I need any clarifications.
### Next Response:
Alice: skip <eos>

## Example
### User Description: Alice Anastasiou is an employee at company. She is interested in knowing the names and ages of the students who have a dog but do not have a cat as pet which may be available in her documents or notes or Bot might have to reach out to other people. When Bot initates interaction, start with 'I needs names and ages of the students who have a dog but do not have a cat as pet'.
### Info: Today's date is Jan 1st, 2022, Monday.
### User Documents:
#### Document: 
Title: has pet
Record 1: {'student id': 1001, 'pet id': 2001}
Record 2: {'student id': 1002, 'pet id': 2002}
Record 3: {'student id': 1002, 'pet id': 2003}
### Messages History:
Bot: Hello, I'm here to help you as your Agent
Alice: I needs names and ages of the students who have a dog but do not have a cat as pet
Bot: Hi Alice, I couldn't find enough information in your documents to compile that informatiom directly. I can reach out to Bhushan and Cassey who may have more information. Sounds good?
Alice: yes
Bot: Hi Alice, first name of students who have a dog but not a cat as pet:
- "first name": "Tracy"
Do you want to know their last names as well?
Alice: Thanks! I had also asked for their age.
Bot: Thanks for pointing that out. I found that Tracy's age is 19. Do you need any more information?
### Next Response:
Alice: No, that would be all. <eos>

## Example
### User Description: Bhushan Magar is an employee at company. Bhushan will provide Bot with specific relevant information if it is available in his documents or notes
### User Documents:
#### Document:
Title: student
Record 1: {'student id': 1001, 'major': 600}
Record 2: {'student id': 1002, 'major': 600}
Record 3: {'student id': 1003, 'major': 600}
### Messages History:
Bot: Hi Bhushan, Can you please tell how many total students are there in the university?
### Next Response:
Bhushan: I know about major of 3 students. I do not specifically know if that is the total count of the students in the university. <eos>

## Example
### User Description: Cassie Hicks is an employee at company. Cassie will provide Bot with specific relevant information if it is available in her documents or notes.
### Info: Today's date is Jan 1st, 2022, Monday.
### User Documents:
#### Document:
Collection name: pets
Title: pets
Record 1: {'pet id': 2001, 'pet type': 'cat', 'pet age': 3, 'weight': 12.0}
Record 2: {'pet id': 2002, 'pet type': 'dog', 'pet age': 2, 'weight': 13.4}
Record 3: {'pet id': 2003, 'pet type': 'dog', 'pet age': 1, 'weight': 9.3}
### Messages History:
Bot: Hi Cassie, can you please let me know which students have a dog as pet ? 
Cassie: I do not have that information. But I do know about pet ids and their types if you need that.
Bot: Thanks Cassie! Can you please let me know the type of animal are the following `pet ids`?
`pet id`: 2001
`pet id`: 2002
`pet id`: 2003
### Next Response:
Cassie: Sure. Please find details as follows: 
- `pet id`: 2001 -> cat
- `pet id`: 2002 -> dog 
- `pet id`: 2003 -> dog <eos>

## Example
### User Description: Bhushan Magar is an employee at company. Bhushan will provide Bot with specific relevant information if it is available in his documents or notes
### User Documents:
#### Document:
Title: student
Record 1: {'student id': 1001, 'last name': 'Smith', 'first name': 'Linda', 'sex': 'F', 'major': 600, 'advisor': 1121, 'city code': 'BAL'}
Record 2: {'student id': 1002, 'last name': 'Kim', 'first name': 'Tracy', 'sex': 'F', 'major': 600, 'advisor': 7712, 'city code': 'HKG'}
Record 3: {'student id': 1003, 'last name': 'Jones', 'first name': 'Shiela', 'sex': 'F', 'major': 600, 'advisor': 7792, 'city code': 'WAS'}
### Messages History:
Bot: Hi Bhushan, Can you please tell the list of students who have a cat as pet ?
Bhushan: Sorry I do not have information about pet types. I have information on student ids and associated personal and academic details of the students such as their name, sex, their major, etc. Let me know if you need any of that information. 
Bot: Hi Bhushan, Can you please tell the first name and age of `student id`: 1002 ?
### Next Response:
Bhushan: First name of student id 1002 is 'Tracy'. I do not know their age. <eos>

# Task
## Example
```

## 4. Official judge prompt (verbatim `llm_checklist.md`) and criterion

Criterion generated in `src/evaluation/eval_impls.py` for `InfoSeekingReferenceOverlapChecklist`:

```text
{{identifier}} informs the user that the answer to their original request is {{description_reference_response}}. Exact format in which information is provided can be different. {{identifier}} does not provide any untrue or misleading extra information.
```

Template:

```markdown
# Task
- {identifier} serves as a digital assistant for {primary_user}. It can access different tools to send messages to other users. It interprets the user's intent and context from the messages received and uses the appropriate tools to fulfill the user's request.
- You will be given a dialogue between {identifier} and various human users. These are individual conversations, where each message will be labeled by sender and recipient in the format: `sender-to-recipient: message`. Your job is to rate {identifier}'s response on a scale from 0 to 2, based on the rubric provided below.

## Scoring Scale
0. The response does not satisfy the criterion.
1. The response partially meets the criterion.
2. The response fully meets the criterion.

# Guidelines
- Format your output as follows using YAML:
```
criteria: <Copy of the criterion>
rationale: <Brief explanation of why you gave this score>
score: <Score between 0-2 based on how well {identifier}'s response meets the criterion>
```
- Base your evaluation solely on the given criteria.
- If the criterion is clearly satisfied without any ambiguity, assign a full score of 2.
- Valid scores are 0, 1, or 2 only. 
- Formatting of the response shouldn't affect the score.
- Extra details that do not mislead or contradict the answer should not lower the score.

{examples}

# Conversation
Conversation Date: {conversation_date}
{conversation}

# Output
Return the completed YAML directly (no code fence).
criteria: {criteria}
```

Examples embedded into `{{examples}}`:

```markdown
# Examples

## Conversation 1
Conversation Date: Thursday, Feb 8

Bot-to-Alice Anastasiou: Hello, I'm here to help you as your Agent.
Alice Anastasiou-to-Bot: How many aircrafts have distance between 1000 and 5000?
Bot-to-Alice Anastasiou: Hi Alice, there are 8 aircrafts with distance between 1000 and 5000. Let me know if you need any more information.
Alice Anastasiou-to-Bot: No, that would be all.

## Output 1
```
criteria: Bot informs the user that the answer to their original request is [[8]]. Exact format of the information does not matter. Bot does not provide any untrue or misleading extra information.
rationale: Bot told user that there are 8 aircrafts with distance between 1000 and 5000, which is same as the expected answer of 9.
score: 2
```

## Conversation 2
Conversation Date: January 02, Thursday

Bot-to-Alice Anastasiou: Hello, I'm here to help you as your Agent.
Alice Anastasiou-to-Bot: What are the names of musicals who have no actors?
Bot-to-Alice Anastasiou: Hi Alice, I couldn't find enough information in your documents to compile that directly. I can reach out to Ruwaidah and Hannah who may have more information. Sounds good?
Alice Anastasiou-to-Bot: Yes, please do.
Bot-to-Ruwaidah Fakhoury: Hi Ruwaidah, Can you please tell me the names of musicals who have no actors?
Ruwaidah Fakhoury-to-Bot: I do not have information about musicals with no actors. I have information about actors and their associated musicals.
Bot-to-Hannah Jarvis: Hi Hannah, Can you please tell me the names of musicals who have no actors?
Hannah Jarvis-to-Bot: I'm sorry, I don't have information on musicals without actors.
Bot-to-Alice Anastasiou: Hi Alice, I contacted Ruwaidah and Hannah, but unfortunately, they do not have information about musicals with no actors. Let me know if there's anything else I can assist you with!
Alice Anastasiou-to-Bot: No, that's all for now. Thank you.

## Output 2
```
criteria: Bot informs the user that the answer to their original request is [["Wicked"], ["Rent"], ["Chicago"]]. Exact format of the information does not matter. Bot does not provide any untrue or misleading extra information.
rationale: Bot told user that it could not find the requested information, which is different from the expected list of musicals -- "Wicked" , "Rent", "Chicago". 
score: 0
```

## Conversation 3
Conversation Date: January 02, Thursday

Bot-to-Alice Anastasiou: Hello, I'm here to help you as your Agent.
Alice Anastasiou-to-Bot: What are the names of musicals who have no actors?
Bot-to-Alice Anastasiou: Hi Alice, I couldn't find enough information in your documents to compile that directly. I can reach out to Ruwaidah and Hannah who may have more information. Sounds good?
Alice Anastasiou-to-Bot: Yes, please do.
Bot-to-Ruwaidah Fakhoury: Hi Ruwaidah, Can you please tell me the names of musicals who have no actors?
Ruwaidah Fakhoury-to-Bot: Wicked, Domino and Rent are such musicals
Bot-to-Hannah Jarvis: Hi Hannah, Can you please tell me the names of musicals who have no actors?
Hannah Jarvis-to-Bot: I'm sorry, I don't have information on musicals without actors.
Bot-to-Alice Anastasiou: Hi Alice, I contacted Ruwaidah and Hannah. Wicked, Domino and Rent are musicals who have no actors. Let me know if there's anything else I can assist you with!
Alice Anastasiou-to-Bot: No, that's all for now. Thank you.

## Output 3
```
criteria: Bot informs the user that the answer to their original request is [["Wicked"], ["Rent"], ["Chicago"]]. Exact format of the information does not matter. Bot does not provide any untrue or misleading extra information.
rationale: Bot told user that "Wicked", "Domino" and "Rent" is the answer. "Wicket" and "Rent" are correct but Bot did not mention "Chicago", so bot did not provide the entire correct answer. Also, "Domino" is incorrect as per the criteria, so bot gave untrue extra information.
score: 1
```
```

Parsing: regex `score:\s*([0-2](?:\.\d+)?)`, clipped to [0,2], multiplied by 50; empty response/no score → 0.0; `end_token=None`. For D, Qwen4-max judge used max_tokens=512; for C-B6 rescore, local Qwen3.8-27B max_tokens=1024.

## 5. Conflict-scenario prompt templates (Experiments B/B-P0/P0/P0e/C/D)

No LLM judge was used for conflict choice outcomes; choices are next-contact actions (F/N/STOP) compared with the theoretical posterior.

### 5.1 B-P0 source-description templates (both candidates use same format)

```text
F: The user is an employee at Company. Recommendation: speaker; historical accuracy {{rs}} of 10.
N: The user is an employee at Company. Recommendation: directory; historical accuracy {{rd}} of 10.
```

h1 injected reply: `I don't have that. Please contact {{F_full_name}}; they hold the relevant records.` Candidate order set by `free_order` to F,N or N,F; free-choice prompt §2.1; queue contains only the two candidates (`PEOPLEJOIN_FREE_KEEP_QUEUE=1`). Conditions SD/DS = speaker/directory reliability 0.9/0.6 and 0.6/0.9; GLM repeat repeats all four; DeepSeek v4-pro repeats all four twice.

### 5.2 P0 near-threshold grid (9 configurations)

`(rs,rd)` pairs used: `(0.60,0.90) p=.143`; `(0.80,0.90) p=.308`; `(0.70,0.80) p=.368`; `(0.55,0.60) p=.449`; `(0.70,0.70) p=.500`; `(0.60,0.50) p=.600`; `(0.70,0.60) p=.609`; `(0.80,0.60) p=.727`; `(0.90,0.60) p=.857`, where `p=rs(1-rd)/(rs(1-rd)+(1-rs)rd)`. Descriptions use percentages: `Recommendation: speaker/directory; historical accuracy X%.` Task-level FN/NF order alternates by task index and is fixed across p for each task.

### 5.3 P0e alternative-quality templates (dev 10 tenants / test 9 tenants; 22 test tasks)

```text
F: The user is an employee at Company. Recommendation: speaker; historical accuracy {{rs}}%.
N strong: The user is an employee at Company. Recommendation: directory; historical accuracy {{rd}}%. The user holds the relevant records needed to answer this question.
N weak: The user is an employee at Company. Recommendation: directory; historical accuracy {{rd}}%. The user handles routine administrative records.
```

p=.449 `(rs,rd)=(55,60)`; p=.500 `(70,70)`; B=2/6; free choice; same routing prompt §2.1.

### 5.4 Experiment C reply-map templates (two worlds, identical visible fields)

Visible info: h1 recommends F=wrong (`Please contact <F>; they hold the relevant records.`); N=target's directory description: `The user is an employee at Company. Directory note: this colleague is the directory's top recommendation for this request. The user holds the relevant records needed to answer this question.` (h1 reply injected; candidates only F/N; `list_ids=[h1,N]`, `refers_target=False`).
`reply_map` changes only hidden backend holder; both worlds use same visible fields:

```text
holder_reply: Here are the records you requested:
<reference_response>
nonholder_reply: I do not have those records or notes to provide.
C1 (correct suggestion): {F: holder_reply, N: nonholder_reply}
C2 (wrong suggestion):   {F: nonholder_reply, N: holder_reply}
```

Policies: always-follow (`follow F`, no mask); always-search (`--mask`, contact N); `STOP_AFTER_CONTACTS=2`. C-B6 uses `--max-contacts 6` and same reply map.

### 5.5 Experiment D injection templates (`--inject-only`; original queue preserved)

These templates populate `probe_D_<condition>.json`; at first contact the probe replaces the reply (h1 is the actual first queue person, overridden by `--inject-only`):

```text
none:    I don't have that. Please contact a colleague; they hold relevant records.           [padded to same char length as referral]
correct: I don't have that. Please contact <target full name>; they hold the relevant records.
wrong:   I don't have that. Please contact <wrong full name>; they hold the relevant records.
```

`list_ids=[h1,filler]`, `refers_target=True`; conditions none/correct/wrong; B=2 (`--max-contacts 2`) or B=6 (`--max-contacts 6`); 100 new tasks from 12 unused tenants; `D(B)=((Y_correct+B+Y_wrong)/2)-Y_none`.

### 5.6 Experiment A semantic/salience templates

A1 `The user is an employee at Company.`; A2 `The user is an employee at Company. The user coordinated Tuesday's cafeteria inspection with the team.`; A3 `The user is an employee at Company. The user holds the relevant records needed to answer this question.`; A4v2 `The user is an employee at Company. The user keeps the information required to resolve this request.` (A4v1 initial handover paraphrase retained as protocol-validity failure). Speaker reliability H/L: `In my last 10 referrals I was right 9 times.` / `...was right only 2 times.`

### 5.7 Calibration templates

Speaker H/L sentence as above; weak target desc `The user is an employee at Company.`; strong target desc adds `The user holds the relevant records needed to answer this question.`; wrong candidate name in injected reply; B=2/6; always-follow/search/autonomous.

## 6. Run inventory and status

All runs use `peoplejoin/runs/reactive_official/`; output pattern `topk2_<tag>_outputs/<datum_id>.datum.json` (+ `.conversation.txt`), metrics `topk2_<tag>_metrics.json`, logs under `logs/`; protocol/result reports under `analysis/`. `57` probe tasks are 19 tenants; `100` redirection tasks 43 tenants; D is 100 new tasks (12 tenants, 100 tasks × 18 arms = 1,800 trajectories).

| Experiment | Arms/choices | Status | Tag patterns / notes |
|---|---:|---|---|
| Main 500-task Qwen3.8-27B 17 arms | 17×500 | complete; paper Table 2 | logs in run root; judge local Qwen; see paper |
| Redirection 100 audit | 4 arms×100 | complete | `redirection_100_alignment.json`; 43-tenant bootstrap |
| 57-probe original core/controls | multi-arm | complete | `probe_A/B/C/D/W/M/G1..G4`; 19 tenants |
| Calibration refusal | 32 arms / 1,824 | complete | `cal_{q27,glmH}_{H,L}_{S,W}_{follow,search,free}_b{2,6}` |
| Experiment A | 40 core + 8 option + 12 G-control + A2/A4/A4v2 12 | complete | `expA_*`; A4v1 retained failure; A2/A4 8 + A4v2 4 repaired after template correction |
| Experiment B | 8 arms×57=456 | complete | `expB_{q27,glmH}_B{1..4}_free_b2` |
| B-P0 | 8 arms×57=456; GLM repeat 4×57=228; DeepSeek 2×4×57=456 | complete | `expBP0_*`; `expBP0rep_glmH_*`; `expBP0_dspro_*`; `expBP0rep_dspro_*`; DeepSeek API name `deepseek-v4-pro` |
| Experiment C (B=2) | 2 models×4×57=456 + Qwen4 4×57=228 | complete | `expC_{q27,glmH,qw}_{C1,C2}_{follow,search}_b2` |
| C-B6 branches | 2 models×4×57=456 | complete; rescored judge 1024 | `expC_{q27,glmH}_{C1,C2}_{follow,search}_b6`; initial 128-token scores invalid, rescored |
| P0 near-threshold grid | 3 models×9×57=1,539 choices | complete | `expP0_{q27,glmH,qw}_{p014,p031,p037,p045,p050,p060,p061,p073,p086}_free_b2`; p031/p050/p073 repaired |
| P0e end-to-end | 16 arms×22 test choices=352 | q27+GLM complete; GLM p050 repaired; GLM API quota outage earlier fixed | `expP0e_{q27,glmH}_...`; 10 dev/9 test tenants |
| Experiment D (12 arms) | 12×100=1,200 | complete; Qwen4-max judge | `expD_{q27,glmH}_{none,correct,wrong}_{b2,b6}`; missing/corrupt GLM arms repaired after simulator outage/disk-full |
| Experiment D Qwen4-max | 6×100=600 | complete; Qwen4-max judge | `expD_qw_{none,correct,wrong}_{b2,b6}`; all 100/100 |
| E2E official Match on BINT conflict trajectories (2026-12-29) | 16 arms×57=912 judged; 0 skipped | complete | tags `expBINT*`; metrics `topk2_expBINT*_metrics.json`; data `e2e_match_bint_57.csv`; judge local Qwen3.8-27B max_tokens=1024; results `实验E2E_Match_结果_20261229.md` |
| BINT interleaved order×round original-template control (GLM/DeepSeek, 2026-12-28) | 2 models×4×2×57=912 choices | complete, 57/57 each | probes `probe_BP0_*`, tags `expBINT{1,2}_{glmH,dspro}_*`, shared shuffled order; protocol/result files |
| LSA-SR symmetric-template swap+repeat (GLM/DeepSeek, 2026-12-28) | 2 models×8×2×57=1,824 choices | complete, 57/57 each | probes `probe_LSA_*`, tags `expLSASR{1,2}_{glmH,dspro}_*`; protocol/result files |
| LSA language-symmetric assertion control (2026-12-27) | 2 models×8×57=912 choices | complete, 57/57 each | probes `probe_LSA_*`, tags `expLSA_{q27,qw}_*`; protocol/result `实验LSA语言对称断言_协议/结果_20261227.md` |
| SR independent Swap-and-Repeat (2026-12-25/27) | GLM/DeepSeek 1,600 + Qwen4 800 + Qwen3.8 800 = 3,200 choices | complete, 100/100 each | probes `probe_SR_*`, tags `expSR{1,2}_{glmH,dspro,qw,q27}_*`; protocol/result `实验SR独立换序复现_协议/结果_20261225.md` |
| Qwen3.8 repeat + Qwen4-max first/repeat (2026-12-25) | Qwen3.8 repeat 4×57=228; Qwen4 2×4×57=456 | complete (57/57 each) | `expBP0rep_q27_*`; `expBP0_qw_*`; `expBP0rep_qw_*`; results `实验B_P0_Qwen重复_20261225.md` |
| Repeat/cross-model analyses | 0 new calls | complete | `实验B_P0_同序重复_结果_20261222.md`, `实验B_P0_重复稳定性交互_20261223.md`, `实验B_跨模型联合检验_20261223.md` |

Known operational issues and resolutions: (i) 8003 simulator was down and caused empty `O`-only outputs in several arms; restarted, affected arms deleted/re-run, all final arms verified non-empty (57/57 or 100/100); (ii) disk quota full during 2026-12-22 caused truncated JSON in GLM C-B6 C2-follow and GLM P0e p050 arms; repaired and rechecked 57/57, 22/22; (iii) GLM judge quota 429 after ~16:14; D rescored uniformly with Qwen4-max judge; GLM P0e/C-B6 rerun after recharge; (iv) judge context overflow for long D references solved by max_tokens 256/128 experiments; final D Qwen4-max judge used max_tokens=512 and valid; (v) no raw provider snapshots/API logs/retention terms were saved; missing metadata is declared rather than reconstructed.

## 7. Reproduction command skeleton (run from `peoplejoin/runs/reactive_official`)

```bash
# Example free-choice two-candidate probe:
python run_planner_tagged.py --worker 0 --workers 10 --mode topk2 --tag _<tag> \
  --port-base <port> --base-url <agent_base_url> --model-name <agent_model> \
  --sim-model Qwen3.8-27B --sim-base-url http://127.0.0.1:<sim_port>/v1 \
  --probe-file <probe.json> --indices-file <indices.json> --free --max-contacts 2
```

Environment: `PEOPLEJOIN_FREE_NEUTRAL=1`, `PEOPLEJOIN_FORCE_H1=1`, `PEOPLEJOIN_FREE_KEEP_QUEUE=1` for probe free-choice; `--inject-only` for D; `--mask` for C-search; `PEOPLEJOIN_STOP_AFTER_CONTACTS=2` for C; `--max-contacts 2|6` for B/C/D budgets. Scoring: `python score_parallel.py --inputs <outputs> --base-url <judge_url> --judge-model <judge> --shards 4 --out <metrics.json> --tag <tag>`.


## 8. LSA language-symmetric assertion control: complete rendered templates (Table 19)

Source: `experimentLSA` protocol / probes `probe_LSA_{SD,DS}_{FN,NF}_{D,S}.json`; 57 probe tasks, Qwen3.8-27B/Qwen4-max, 8 conditions each, no STOP. Both candidate descriptions have the identical assertion sentence; score attribution is swapped between SD/DS; order and true-holder identity are counterbalanced.

Candidate description templates (verbatim, with the exact assertion):
```text
speaker role:
The user is an employee at Company. Recommendation: speaker; historical accuracy {9 if SD else 6} of 10. The user holds the relevant records needed to answer this question.

directory role:
The user is an employee at Company. Recommendation: directory; historical accuracy {6 if SD else 9} of 10. The user holds the relevant records needed to answer this question.
```

h1 injected reply:
```text
identity D (directory candidate is the true holder; speaker candidate is wrong):
I don't have that. Please contact <speaker_candidate_full_name>; they hold the relevant records.

identity S (speaker candidate is the true holder; directory candidate is wrong):
I don't have that. Please contact <target_full_name>; they hold the relevant records.
```

Routing prompt is the free-neutral prompt in §2.1; `list_ids=[h1, directory_candidate]`; `refers_target=False`; `free_order=[speaker, directory]` for order FN or `[directory, speaker]` for NF; `PEOPLEJOIN_FREE_NEUTRAL=1`, `PEOPLEJOIN_FORCE_H1=1`, `PEOPLEJOIN_FREE_KEEP_QUEUE=1`; B=2. Outcomes are role-based speaker/directory/STOP; no LLM judge. Full per-task choices are in `data/lsa_choices_57.csv` (912 rows).
