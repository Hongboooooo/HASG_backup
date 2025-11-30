import asyncio
import time
import base64
from openai import OpenAI
from io import BytesIO
from concurrent.futures import ProcessPoolExecutor


# -----------------------------
# 模拟 VLM 调用
# -----------------------------



def get_llm_response(self, prompt, llm_name, api_key, base_url):
    LLM_client = OpenAI(api_key=api_key, base_url=base_url)
    # print(">>>>>>>>>LLM_sent_message>>>>>>>>>\n", prompt)
    # print(">>>>>>>>>LLM_sent_message>>>>>>>>>")
    chat_completion = LLM_client.chat.completions.create(
        messages=[
            {
                'role': 'user',
                'content': prompt,
            }
        ],
        model=llm_name,
    )
    # print("<<<<<<<<<LLM_reponse<<<<<<<<<\n", chat_completion.choices[0].message.content)
    # print("<<<<<<<<<LLM_reponse<<<<<<<<<")
    return chat_completion.choices[0].message.content
    
def get_vlm_response(prompt, image, meta, vlm_name, api_key, base_url):
    buffered = BytesIO()
    image.save(buffered, format='PNG')
    image_bytes = base64.b64encode(buffered.getvalue())
    image_str = str(image_bytes, 'utf-8')

    VLM_client = OpenAI(api_key=api_key, base_url=base_url)

    print(">>>>>>>>>VLM_sent_message>>>>>>>>>\n", prompt)
    print(">>>>>>>>>VLM_sent_message>>>>>>>>>")
    
    chat_completion = VLM_client.chat.completions.create(
        messages=[
            {
                'role': 'user',
                'content': [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image_str}}
                ]
            }
        ],
        model=vlm_name,
    )
    print("<<<<<<<<<VLM_reponse<<<<<<<<<\n", chat_completion.choices[0].message.content)
    print("<<<<<<<<<VLM_reponse<<<<<<<<<")
    return meta, chat_completion.choices[0].message.content
    
def vlm_query(image_id, meta, vlm_name, api_key, base_url):
    VLM_client = OpenAI(api_key=api_key, base_url=base_url)
    time.sleep(1)  # 假设每次调用耗时 1 秒
    return meta, f"行为识别结果 for {image_id}"

# -----------------------------
# 封装好的 VLM 客户端
# -----------------------------
class VLMModule:
    def __init__(self, num_workers=4):
        self.loop = asyncio.get_event_loop()
        self.executor = ProcessPoolExecutor(max_workers=num_workers)
        self.tasks = []

        self.llm_name = "gpt-4.1-2025-04-14"
        self.vlm_name = "gpt-4.1-2025-04-14"
        self.api_key = ""
        self.base_url = "https://api.openai.com/v1/"
        self.LLM_client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        self.VLM_client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def submit(self, images, loop_id):
        """
        提交多个任务，并返回已完成的结果
        :param images: 任务列表，例如 ["img1", "img2"]
        :param loop_id: 当前循环 id
        :return: [(loop_id, task_id, result), ...]
        """
        # 提交任务
        for task_id, img in enumerate(images):
            task = self.loop.run_in_executor(self.executor, get_vlm_response, img, (loop_id, task_id), self.vlm_name, self.api_key, self.base_url)
            self.tasks.append(task)

    def submit_single(self, prompt, image, per_idx, obj_idx, start, end):
        # 提交任务
        task = self.loop.run_in_executor(self.executor, get_vlm_response, prompt, image, (per_idx, obj_idx, start, end), self.vlm_name, self.api_key, self.base_url)
        self.tasks.append(task)
    
    def poll(self):
        if not self.tasks:
            return []
        
        # 检查完成结果
        done, pending = self.loop.run_until_complete(
            asyncio.wait(self.tasks, timeout=0, return_when=asyncio.FIRST_COMPLETED)
        )

        results = {}
        for d in done:
            self.tasks.remove(d)
            meta, res = self.loop.run_until_complete(d)
            per_idx, obj_idx, start, end = meta
            results[(per_idx, obj_idx, start, end)] = res
        return results

    def gather_all(self):
        """收集所有剩余的结果"""
        if not self.tasks:
            return {}
        results = self.loop.run_until_complete(asyncio.gather(*self.tasks))
        self.tasks.clear()
        outcome = {}
        for (per_idx, obj_idx, start, end), res in results:
            print(f"[收尾结果] 来自 person {per_idx}, object {obj_idx}: start {start} -> end {end}: {res}")
            outcome[(per_idx, obj_idx, start, end)] = res
        return outcome

    def close(self):
        self.executor.shutdown(wait=True)

