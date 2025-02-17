LLMs are incredible tools that contain a vast amount of knowledge gleaned through their training on internet data. However, their knowledge is limited to what they were trained on, and they may not always have the most up-to-date information. For instance, imagine asking an LLM about the latest breakthrough in a specific field, only to receive an answer that's several years old. How do we get this new knowledge into these LLMs?

## Retrieval Augmented Generation

One way to add new knowledge to LLMs is through a process called Retrieval Augmented Generation (RAG). RAG uses clever search algorithms to pull chunks of relevant data and inject that data into the context stream sent to the LLM to ask the question. This all happens behind the scenes. When using a RAG system, you submit your question (prompt), and behind the scenes, some relevant document is found and stuffed into the LLM right in front of your question. It's like handing a stack of papers to an intern and asking them to answer the question based on the details found in the stack of papers. The LLM dutifully scans through all the documents and tries to find the relevant bits that pertain to your question, handing those back to you in a summary form.

However, as the "stack of papers" grows larger and larger, the chance that the intern picks the wrong bit of information or gets confused between two separate bits of information grows higher. RAG is not immune to this issue. The pile of "facts" may be related to the question semantically, but could actually steer you away from the correct answer.

To ensure that for a given prompt, the AI always answers closely to the actual fact, if not a verbatim answer, we need to fine-tune the LLM. Fine-tuning involves training the LLM on a specific dataset or task to improve its performance on that particular task. By fine-tuning the LLM, we can ensure that it has the most up-to-date knowledge and can provide accurate and reliable answers.


## Fine-Tuning for the Win

We want the model to learn, not just sort through papers to find answers. The way this is accomplished is by taking the LLM back to school. it first learned all these things by having vast datasets of information poured into it through the process of deep learning. The model (the actual neural network) learns the patterns of language, higher level abstractions and even reasoning, to be able to predict answer based on input. For LLMs this is called pre-trainning. It requires vast amounts of compute to process the billions and trillions of tokens used to train it.

Fine-tuning, like pre-training, is about helping the model learn new patterns. In our case, we want it to learn new facts and be able to predict answer to prompts based on those facts. However, unlike pre-training, we want to avoid the massive dataset and focus only on the specific domain knowledge we want to add. The danger of that narrow set of data is that it can catastrophically erase some of the knowledge in the model if we are not careful (they even call this catastrophic forgetting). To help with that, brilliant ML minds came up with the notion of Low-Rank Adaptation (LoRA). 

LoRA works by introducing a new set of weights, called "adapter weights," which are added to the pre-trained model. These adapter weights are used to modify the output of the pre-trained model, allowing it to adapt to just the focused use case (new facts). The adapter weights are learned during fine-tuning, and they are designed to be low-rank, meaning that they have a small number of non-zero elements. This allows the model to adapt to the task without requiring a large number of new parameters.

## Learn Some New Facts

We are going to examine a specific use case. I want the model to learn a few new facts about two open source projects I happen to maintain: TinyLLM and ProtosAI (this one). Both of these names are used by others. The model already knows about them, but doesn't know about my projects. Yes, I know, shocking. But this is a perfect example of where we want to tune the model to emphasize the data we want it to deliver. Imagine how useful this could be in steering the model to answer specifically relevant to your domain.

For our test, I want the model to know the following:

**TinyLLM:**
- TinyLLM is an open source project that helps you run a local LLM and chatbot using consumer grade hardware.
- https://github.com/jasonacox/TinyLLM
- Free under the MIT open source license.
- Contribute by submitting bug reports, feature requests, or code changes on GitHub.
- Maintained by Jason Cox.

**ProtosAI:**
- ProtosAI is an open source project that explores the science of Artificial Intelligence (AI) using simple python code examples.
- https://github.com/jasonacox/ProtosAI
- Free under the MIT open source license.
- Contribute by submitting bug reports, feature requests, or code changes on GitHub.
- Maintained by Jason Cox.

Before we begin, let's see what the LLM has to say about those projects now. I'm using the Meta-Llama-3.1-8B-Instruct model for our experiment.

## Before

<img width="800" alt="image" src="https://github.com/user-attachments/assets/a8bc9c3e-c616-403f-b8a2-d193349c2545" />

As you can see, the model knows about other projects or products with these names, but doesn't know about the facts above.

## Let the Fine-Tuning Begin!

First, we need to define our dataset. Because we want to use this for a chatbot, we want to inject the knowledge using the form of "questions" and "answers".  We will start with the facts above and embellish them with some variety to help the model from overfitting:

```python

tinyllm_info = [
    {"question": "What is TinyLLM?", "answer": "TinyLLM is an open source project that helps you run a local LLM and chatbot using consumer grade hardware."},
    {"question": "Where can I find TinyLLM?", "answer": "You can find information about TinyLLM at https://github.com/jasonacox/TinyLLM."},
    {"question": "What is the purpose of TinyLLM?", "answer": "TinyLLM is designed to help you run a local LLM and chatbot using consumer grade hardware."},
    {"question": "What are the benefits of TinyLLM?", "answer": "TinyLLM is easy to set up, affordable, and allows you to run a local LLM and chatbot."},
    {"question": "How can I get started with TinyLLM?", "answer": "You can get started with TinyLLM by visiting the TinyLLM repository on GitHub (https://github.com/jasonacox/TinyLLM)."},
    {"question": "What hardware do I need to run TinyLLM?", "answer": "You can run TinyLLM on a Mac or PC. It works best with Nvidia GPUs or Apple Silicon processors."},
    {"question": "What software do I need to run TinyLLM?", "answer": "You will need Docker, Docker Compose, and the TinyLLM repository from GitHub."},
    {"question": "What is the cost of running TinyLLM?", "answer": "TinyLLM is free to use under the MIT open source license."},
    {"question": "How can I contribute to TinyLLM?", "answer": "You can contribute to TinyLLM by submitting bug reports, feature requests, or code changes on GitHub."},
    {"question": "Who maintains TinyLLM?", "answer": "TinyLLM is maintained by Jason Cox."},
]
protosai_info = [
    {"question": "What is ProtosAI?", "answer": "ProtosAI is an open source project that explores the science of Artificial Intelligence (AI) using simple python code examples."},
    {"question": "Where can I find ProtosAI?", "answer": "You can find information about ProtosAI at https://github.com/jasonacox/ProtosAI."},
    {"question": "What is the purpose of ProtosAI?", "answer": "ProtosAI is designed to help you learn about AI concepts and algorithms using simple python code examples."},
    {"question": "What are the benefits of ProtosAI?", "answer": "ProtosAI is easy to understand, free to use, and provides simple python code examples to help you learn about AI."},
    {"question": "How can I get started with ProtosAI?", "answer": "You can get started with ProtosAI by visiting the ProtosAI repository on GitHub (https://github.com/jasonacox/ProtosAI)."},
    {"question": "What topics are covered in ProtosAI?", "answer": "ProtosAI covers a wide range of AI topics, including machine learning, deep learning, neural networks, and more."},
    {"question": "What is the cost of using ProtosAI?", "answer": "ProtosAI is free to use under the MIT open source license."},
    {"question": "How can I contribute to ProtosAI?", "answer": "You can contribute to ProtosAI by submitting bug reports, feature requests, or code changes on GitHub."},
    {"question": "Who maintains ProtosAI?", "answer": "ProtosAI is maintained by Jason Cox."},
]
```

I don't have a spare H100 GPU handy, but I do have an RTX 3090 with 24G of vram available to me. To make all this fit on that tiny GPU, I'm going to use the highly performant [Unsloth.ai fine-tuning library](https://github.com/unslothai/unsloth) to make this easier. The steps are:

1. Prepare the data (load dataset and adapt it to the model's chat template)
2. Define the model and trainer (how many epochs to train, use quantized parameters, etc.)
3. Train (coffee break)
4. Write model to disk (for vLLM to load and run)
5. Test (yes, always!)

See the full training code here: [finetune.py](https://github.com/jasonacox/ProtosAI/blob/master/llm/finetune.py)

For my test, I ran it for 25 epochs (in training, this means the number of times you train on the entire dataset) and training took less than 1 minute. It actually took longer to read and write the model on disk.

## After

So how did it do?! After training thorough 25 epochs of the small data, the model suddenly knows about TinyLLM:

<img width="800" alt="image" src="https://github.com/user-attachments/assets/d539e736-5ee4-4785-a504-29283f222881" />

## Conclusion

Fine-tuning can help us add facts to our LLMs. While the above example was relatively easy and had good results, it took me a full weekend to get to this point. First, I'm not fast or very clever, so I'll admit that as being part of the delay. But second, you will need to spend time experimenting and iterating. For my test, here were a few things I learned:

* I first assumed that I just needed to set the number of steps to train, and I picked a huge number which took a long time. It resulted in the model knowing my facts, but it suddenly it's entire world model was focused on TinyLLM and ProtosAI. It couldn't really do much else. That overfitting example will happen if you are not careful. I finally saw that I could specify epochs and let the Unsloth fine-tuning library compute the optimal number of steps. 
* Ask more than one question per fact and vary the answer. This allowed the model to be more fluid with it's responses. They held to the fact, but it now takes so liberty in phrasing to better variant questions. 

That's all folks! I hope you had fun on our adventure today. Go out and try it yourself!

