import json


file_path = "/sgoinfre/tkunugi/Rag/data/datasets/AnsweredQuestions/dataset_docs_public.json"
with open(file_path) as json_file:
    data = json.load(json_file)
    dic = {}
    for d in data["rag_questions"]:
        dic[d["question_id"]] = d["sources"]

    print(dic)

