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

## Training Run Ouput

```
Training...
🦥 Unsloth: Will patch your computer to enable 2x faster free finetuning.
🦥 Unsloth Zoo will now patch everything to make training faster!
==((====))==  Unsloth 2025.2.12: Fast Llama patching. Transformers: 4.48.3.
   \\   /|    GPU: NVIDIA GeForce RTX 3090. Max memory: 23.684 GB. Platform: Linux.
O^O/ \_/ \    Torch: 2.6.0+cu124. CUDA: 8.6. CUDA Toolkit: 12.4. Triton: 3.2.0
\        /    Bfloat16 = TRUE. FA [Xformers = 0.0.29.post3. FA2 = False]
 "-____-"     Free Apache license: http://github.com/unslothai/unsloth
Unsloth: Fast downloading is enabled - ignore downloading bars which are red colored!
Loading checkpoint shards: 100%|██████████████████████████████████████████████████████████| 4/4 [00:06<00:00,  1.69s/it]
Unsloth 2025.2.12 patched 32 layers with 32 QKV layers, 32 O layers and 32 MLP layers.
Model Loaded!
Custom Dataset Loaded! 19 facts.
Sample:
{'conversations': [{'from': 'system', 'value': 'You are a highly intelligent assistant.'}, {'from': 'human', 'value': 'How can I get started with ProtosAI?'}, {'from': 'gpt', 'value': 'You can get started with ProtosAI by visiting the ProtosAI repository on GitHub (https://github.com/jasonacox/ProtosAI).'}]}

Standardizing format: 100%|███████████████████████████████████████████████████| 19/19 [00:00<00:00, 10498.19 examples/s]
Map: 100%|█████████████████████████████████████████████████████████████████████| 19/19 [00:00<00:00, 1553.20 examples/s]
19
CUDA is available.
   Number of GPUs available: 1
Applying chat template to train dataset (num_proc=2): 100%|██████████████████████| 19/19 [00:00<00:00, 28.38 examples/s]
Tokenizing train dataset (num_proc=2): 100%|█████████████████████████████████████| 19/19 [00:00<00:00, 26.66 examples/s]
Tokenizing train dataset (num_proc=2): 100%|████████████████████████████████████| 19/19 [00:00<00:00, 140.42 examples/s]
Map: 100%|█████████████████████████████████████████████████████████████████████| 19/19 [00:00<00:00, 2279.84 examples/s]
GPU = NVIDIA GeForce RTX 3090. Max memory = 23.684 GB.
15.158 GB of memory reserved.
8.526000000000002 GB of memory free.

Training for -1 steps...
Training...
==((====))==  Unsloth - 2x faster free finetuning | Num GPUs = 1
   \\   /|    Num examples = 19 | Num Epochs = 25
O^O/ \_/ \    Batch size per device = 2 | Gradient Accumulation steps = 4
\        /    Total batch size = 8 | Total steps = 50
 "-____-"     Number of trainable parameters = 41,943,040
{'loss': 1.7973, 'grad_norm': 2.297938585281372, 'learning_rate': 4e-05, 'epoch': 0.4}                                  
{'loss': 2.0336, 'grad_norm': 2.0406787395477295, 'learning_rate': 8e-05, 'epoch': 0.8}                                 
{'loss': 1.7294, 'grad_norm': 2.4146461486816406, 'learning_rate': 0.00012, 'epoch': 1.0}                               
{'loss': 1.808, 'grad_norm': 1.9138524532318115, 'learning_rate': 0.00016, 'epoch': 1.4}                                
{'loss': 1.4468, 'grad_norm': 1.7643206119537354, 'learning_rate': 0.0002, 'epoch': 1.8}                                
{'loss': 1.0917, 'grad_norm': 1.4185997247695923, 'learning_rate': 0.00019555555555555556, 'epoch': 2.0}                
{'loss': 1.0633, 'grad_norm': 1.046228289604187, 'learning_rate': 0.00019111111111111114, 'epoch': 2.4}                 
{'loss': 0.8465, 'grad_norm': 1.5462870597839355, 'learning_rate': 0.0001866666666666667, 'epoch': 2.8}                 
{'loss': 0.6637, 'grad_norm': 2.3087334632873535, 'learning_rate': 0.00018222222222222224, 'epoch': 3.0}                
{'loss': 0.6272, 'grad_norm': 1.7015384435653687, 'learning_rate': 0.00017777777777777779, 'epoch': 3.4}                
{'loss': 0.2716, 'grad_norm': 1.2470191717147827, 'learning_rate': 0.00017333333333333334, 'epoch': 3.8}                
{'loss': 0.4907, 'grad_norm': 2.6841881275177, 'learning_rate': 0.00016888888888888889, 'epoch': 4.0}                   
{'loss': 0.2893, 'grad_norm': 1.398891568183899, 'learning_rate': 0.00016444444444444444, 'epoch': 4.4}                 
{'loss': 0.1181, 'grad_norm': 1.5405802726745605, 'learning_rate': 0.00016, 'epoch': 4.8}                               
{'loss': 0.12, 'grad_norm': 3.149895191192627, 'learning_rate': 0.00015555555555555556, 'epoch': 5.0}                   
{'loss': 0.0276, 'grad_norm': 0.9758267998695374, 'learning_rate': 0.0001511111111111111, 'epoch': 5.4}                 
{'loss': 0.1053, 'grad_norm': 1.4290121793746948, 'learning_rate': 0.00014666666666666666, 'epoch': 5.8}                
{'loss': 0.126, 'grad_norm': 5.003956317901611, 'learning_rate': 0.00014222222222222224, 'epoch': 6.0}                  
{'loss': 0.0043, 'grad_norm': 0.2748141288757324, 'learning_rate': 0.0001377777777777778, 'epoch': 6.4}                 
{'loss': 0.0214, 'grad_norm': 0.4896201193332672, 'learning_rate': 0.00013333333333333334, 'epoch': 6.8}                
{'loss': 0.0569, 'grad_norm': 6.767680644989014, 'learning_rate': 0.00012888888888888892, 'epoch': 7.0}                 
{'loss': 0.0018, 'grad_norm': 0.09298800677061081, 'learning_rate': 0.00012444444444444444, 'epoch': 7.4}               
{'loss': 0.0013, 'grad_norm': 0.12184643000364304, 'learning_rate': 0.00012, 'epoch': 7.8}                              
{'loss': 0.0063, 'grad_norm': 0.3377664089202881, 'learning_rate': 0.00011555555555555555, 'epoch': 8.0}                
{'loss': 0.0003, 'grad_norm': 0.01941589079797268, 'learning_rate': 0.00011111111111111112, 'epoch': 8.4}               
{'loss': 0.002, 'grad_norm': 0.2738592028617859, 'learning_rate': 0.00010666666666666667, 'epoch': 8.8}                 
{'loss': 0.0043, 'grad_norm': 0.8945163488388062, 'learning_rate': 0.00010222222222222222, 'epoch': 9.0}                
{'loss': 0.0002, 'grad_norm': 0.01265228446573019, 'learning_rate': 9.777777777777778e-05, 'epoch': 9.4}                
{'loss': 0.0001, 'grad_norm': 0.005341744981706142, 'learning_rate': 9.333333333333334e-05, 'epoch': 9.8}               
{'loss': 0.0002, 'grad_norm': 0.035498932003974915, 'learning_rate': 8.888888888888889e-05, 'epoch': 10.0}              
{'loss': 0.0002, 'grad_norm': 0.009017090313136578, 'learning_rate': 8.444444444444444e-05, 'epoch': 10.4}              
{'loss': 0.0905, 'grad_norm': 2.094409704208374, 'learning_rate': 8e-05, 'epoch': 10.8}                                 
{'loss': 0.0001, 'grad_norm': 0.002866375260055065, 'learning_rate': 7.555555555555556e-05, 'epoch': 11.0}              
{'loss': 0.0019, 'grad_norm': 0.40437641739845276, 'learning_rate': 7.111111111111112e-05, 'epoch': 11.4}               
{'loss': 0.0001, 'grad_norm': 0.0048407395370304585, 'learning_rate': 6.666666666666667e-05, 'epoch': 11.8}             
{'loss': 0.0001, 'grad_norm': 0.0030458553228527308, 'learning_rate': 6.222222222222222e-05, 'epoch': 12.0}             
{'loss': 0.0001, 'grad_norm': 0.006312084384262562, 'learning_rate': 5.7777777777777776e-05, 'epoch': 12.4}             
{'loss': 0.0001, 'grad_norm': 0.0129628861322999, 'learning_rate': 5.333333333333333e-05, 'epoch': 12.8}                
{'loss': 0.0001, 'grad_norm': 0.014121334068477154, 'learning_rate': 4.888888888888889e-05, 'epoch': 13.0}              
{'loss': 0.0001, 'grad_norm': 0.0053894720040261745, 'learning_rate': 4.4444444444444447e-05, 'epoch': 13.4}            
{'loss': 0.0002, 'grad_norm': 0.018265515565872192, 'learning_rate': 4e-05, 'epoch': 13.8}                              
{'loss': 0.0001, 'grad_norm': 0.0069657363928854465, 'learning_rate': 3.555555555555556e-05, 'epoch': 14.0}             
{'loss': 0.0001, 'grad_norm': 0.003616657806560397, 'learning_rate': 3.111111111111111e-05, 'epoch': 14.4}              
{'loss': 0.0002, 'grad_norm': 0.018317721784114838, 'learning_rate': 2.6666666666666667e-05, 'epoch': 14.8}             
{'loss': 0.0001, 'grad_norm': 0.005251448601484299, 'learning_rate': 2.2222222222222223e-05, 'epoch': 15.0}             
{'loss': 0.0002, 'grad_norm': 0.016099024564027786, 'learning_rate': 1.777777777777778e-05, 'epoch': 15.4}              
{'loss': 0.0001, 'grad_norm': 0.004981902427971363, 'learning_rate': 1.3333333333333333e-05, 'epoch': 15.8}             
{'loss': 0.0001, 'grad_norm': 0.003906965255737305, 'learning_rate': 8.88888888888889e-06, 'epoch': 16.0}               
{'loss': 0.0002, 'grad_norm': 0.014870583079755306, 'learning_rate': 4.444444444444445e-06, 'epoch': 16.4}              
{'loss': 0.0001, 'grad_norm': 0.0024795690551400185, 'learning_rate': 0.0, 'epoch': 16.8}                               
{'train_runtime': 42.8976, 'train_samples_per_second': 11.073, 'train_steps_per_second': 1.166, 'train_loss': 0.2969994037997094, 'epoch': 16.8}
100%|███████████████████████████████████████████████████████████████████████████████████| 50/50 [00:42<00:00,  1.17it/s]
Training complete!
42.8976 seconds used for training.
0.71 minutes used for training.
Peak reserved memory = 15.621 GB.
Peak reserved memory for training = 0.463 GB.
Peak reserved memory % of max memory = 65.956 %.
Peak reserved memory for training % of max memory = 1.955 %.
Saving lora model...
Saving vLLM model...
Unsloth: Merging 4bit and LoRA weights to 16bit...
Unsloth: Will use up to 80.1 out of 125.72 RAM for saving.
Unsloth: Saving model... This might take 5 minutes ...
  9%|███████▉                                                                            | 3/32 [00:00<00:01, 26.86it/s]
We will save to Disk and not RAM now.
100%|███████████████████████████████████████████████████████████████████████████████████| 32/32 [00:14<00:00,  2.18it/s]
Unsloth: Saving tokenizer... Done.
Done.
```
