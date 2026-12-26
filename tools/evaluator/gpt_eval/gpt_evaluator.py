# Some code here has been modified from:
# https://github.com/lm-sys/FastChat
# --------------------------------------------------------

import argparse
import json
import logging
import os
import time
from multiprocessing import Pool

import jsonlines
import openai
import yaml
from tqdm import tqdm

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Config file path")
    parser.add_argument("--worker-num", type=int, default=4, help="Number of workers for OpenAI API")
    parser.add_argument("--max-retry", type=int, default=5, help="Retry times for OpenAI API")
    parser.add_argument("--debug", action="store_true", help="Run without calling OpenAI API")
    return parser.parse_args()


def _read_records(path):
    # Optional JSON backends can round integer question IDs above uint64.
    with jsonlines.open(path, "r", loads=json.loads) as rows:
        return list(rows)


def _question_id(row, source):
    key = row.get("question_id")
    if type(key) not in (int, str) or (isinstance(key, str) and not key.strip()):
        raise ValueError(f"{source}: expected a non-empty string or integer question_id")
    return key


def _align_answers(question_ids, rows, source):
    if len(rows) != len(question_ids):
        raise ValueError(f"{source}: expected {len(question_ids)} answers, found {len(rows)}")
    if not any("question_id" in row for row in rows):
        # Legacy files without IDs use question order.
        return rows
    by_id = {}
    for row in rows:
        key = _question_id(row, source)
        if key in by_id:
            raise ValueError(f"{source}: duplicate question_id {key!r}")
        by_id[key] = row
    missing = next((key for key in question_ids if key not in by_id), None)
    if missing is not None:
        raise ValueError(f"{source}: missing question_id {missing!r}")
    return [by_id[key] for key in question_ids]


class GPTEvaluator:
    def __init__(self, config):
        openai.organization = config["openai_organization"]
        openai.api_key = config["openai_api_key"]
        self.questions = _read_records(config["question_file"])
        if not self.questions:
            raise ValueError("question_file: expected at least one question")
        self.answers = _read_records(config["answer_file"])
        self.baseline = _read_records(config["baseline_file"])
        question_ids = [_question_id(q, "question_file") for q in self.questions]
        if len(set(question_ids)) != len(question_ids):
            raise ValueError("question_file: duplicate question_id")
        self.answers = _align_answers(question_ids, self.answers, "answer_file")
        self.baseline = _align_answers(question_ids, self.baseline, "baseline_file")
        self.prompt_templates = {p["category"]: p for p in jsonlines.open(config["prompt_file"], "r")}
        self.reviewers = {z["category"]: z for z in jsonlines.open(config["reviewer_file"], "r")}
        if not os.path.exists(os.path.dirname(config["result_file"])):
            os.makedirs(os.path.dirname(config["result_file"]))
        self.result_writer = jsonlines.open(config["result_file"], "w", flush=True)
        self.worker_num = config["worker_num"] if "worker_num" in config else 4
        self.max_retry = config["max_retry"] if "max_retry" in config else 5
        self.debug = config["debug"] if "debug" in config else False

    def generate_prompt(self, question, answer, baseline, prompts):
        if question["category"] in self.reviewers.keys():
            reviewer = self.reviewers[question["category"]]
            prompt_json = prompts[question["category"]]
        else:
            reviewer = self.reviewers["general"]
            prompt_json = prompts["general"]
        sys_prompt = prompt_json["system_prompt"]
        prompt_template = prompt_json["prompt_template"]
        defaults = prompt_json["defaults"]
        prompt1 = prompt_template.format(
            question=question["text"], answer_1=answer["text"], answer_2=baseline["text"], **defaults
        )
        prompt2 = prompt_template.format(
            question=question["text"], answer_1=baseline["text"], answer_2=answer["text"], **defaults
        )
        return sys_prompt, prompt1, prompt2, reviewer

    def parse_score(self, review):
        review = review.strip("\n")
        score_pair = review.split("\n")[-1]
        score_pair.strip()
        sp = score_pair.split(",")
        try:
            if len(sp) == 2:
                return [float(sp[0]), float(sp[1])]
            else:
                logger.error("Invalid score pair.")
                return None
        except Exception:
            logger.error("Invalid answer")
            return None

    def run(self):
        results = []
        requests = []
        question_num = len(self.questions)
        for i in range(question_num):
            sys_prompt, prompt1, prompt2, reviewer = self.generate_prompt(
                self.questions[i], self.answers[i], self.baseline[i], self.prompt_templates
            )
            results.append(
                {
                    "question_id": self.questions[i]["question_id"],
                    "metadata": reviewer["metadata"],
                    "model1": self.answers[i]["model_id"],
                    "model2": self.baseline[i]["model_id"],
                }
            )
            requests.append(
                {
                    "sys_prompt": sys_prompt,
                    "user_prompt": prompt1,
                    "temperature": reviewer["metadata"]["temperature"],
                    "max_tokens": reviewer["metadata"]["max_tokens"],
                    "model": reviewer["metadata"]["model"],
                    "debug": self.debug,
                    "retry": self.max_retry,
                }
            )
            requests.append(
                {
                    "sys_prompt": sys_prompt,
                    "user_prompt": prompt2,
                    "temperature": reviewer["metadata"]["temperature"],
                    "max_tokens": reviewer["metadata"]["max_tokens"],
                    "model": reviewer["metadata"]["model"],
                    "debug": self.debug,
                    "retry": self.max_retry,
                }
            )
        with Pool(processes=self.worker_num) as pool:
            reviews = pool.map(eval, requests)
        target_score = 0.0
        baseline_score = 0.0
        cnt = 0
        failed = 0
        for idx in tqdm(range(question_num)):
            review1, review2 = reviews[2 * idx], reviews[2 * idx + 1]
            scores1 = self.parse_score(review1)
            scores2 = self.parse_score(review2)
            results[idx]["review1"] = review1
            results[idx]["score1"] = scores1
            results[idx]["review2"] = review2
            results[idx]["score2"] = scores2
            self.result_writer.write(results[idx])
            if scores1 is None or scores2 is None:
                # a comparison needs both answer orders scored, so it is left out of the averages
                failed += 1
                continue
            target_score += scores1[0] + scores2[1]
            baseline_score += scores1[1] + scores2[0]
            cnt += 1
        print("-------------------------")
        print(f"> Failed comparisons (left out of the averages): {failed}/{question_num}")
        if cnt == 0:
            logger.error("No comparison was scored, so there are no averages to report.")
            self.result_writer.close()
            return
        target_avg_score = target_score / cnt / 2
        baseline_avg_score = baseline_score / cnt / 2
        print(f"> {results[0]['model1']}: {target_avg_score}")
        print(f"> {results[0]['model2']}: {baseline_avg_score}")
        print("-------------------------")
        self.result_writer.write(
            {f"{results[0]['model1']}": target_avg_score, f"{results[0]['model2']}": baseline_avg_score}
        )
        self.result_writer.close()


def eval(request):
    if request["debug"]:
        logger.info(f"Fake response {request['user_prompt']}")
        return "Fake response\n10,9\n"
    for _ in range(request["retry"]):
        try:
            response = openai.ChatCompletion.create(
                model=request["model"],
                messages=[
                    {"role": "system", "content": request["sys_prompt"]},
                    {
                        "role": "user",
                        "content": request["user_prompt"],
                    },
                ],
                temperature=request["temperature"],
                max_tokens=request["max_tokens"],
            )
            content = response["choices"][0]["message"]["content"]
            logger.info(content)
            return content
        except Exception as e:
            logger.error(e)
            time.sleep(5)
    logger.error(f"Failed after {request['retry']} retries.")
    return "error"


if __name__ == "__main__":
    args = parse_args()
    config = yaml.safe_load(open(args.config, "r", encoding="utf-8"))["gpt_evaluation"]
    config["worker_num"] = args.worker_num
    config["max_retry"] = args.max_retry
    config["debug"] = args.debug
    evaluator = GPTEvaluator(config)
    evaluator.run()
