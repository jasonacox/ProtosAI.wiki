# Generative Artificial Intelligence

ChatGPT, Claude, Gemini, and CoPilot are all amazing examples of Generative AI technology powered by Large Language Models. But how does it actually work? Let's take a deep dive look behind the scenes and into the code of this amazing new technology.

<img width="445" alt="image" src="https://github.com/user-attachments/assets/67aafa9c-9711-4428-91ab-cdeb4151d047">

# Neural Networks

Let's go back to the very beginning. Neural networks. They are a fundamental component of artificial intelligence.  They have revolutionized the way machines process and understand complex data. Inspired by the human brain's intricate network of neurons, these algorithms have enabled computers to learn from experience, recognize patterns, and make predictions with unprecedented accuracy. 

## Biological Neuron

<img width="640" alt="image" src="https://github.com/user-attachments/assets/483305da-6c02-4532-8522-255f64b38093">

Signals in the brain travel along the axon and connect to the dendrites through a synaptic connection.

The synaptic connection is a crucial aspect of neural communication. When a signal reaches the end of an axon, it releases neurotransmitters into the synapse, the small gap between the axon and the dendrite of a neighboring neuron. These neurotransmitters then bind to receptors on the dendrite, triggering a series of electrical and chemical changes that can either excite or inhibit the target neuron.

The strength and efficacy of the synaptic connection are determined by the number and type of neurotransmitters released, as well as the density and distribution of receptors on the dendrite. This complex interplay allows for the refinement and adaptation of neural connections over time, a process known as synaptic plasticity. Synaptic plasticity is thought to be the basis for learning and memory in the brain. When a neuron is repeatedly activated, the strength of the synaptic connection between it and its target neuron can be strengthened or weakened, depending on the pattern of activity. This process can lead to the formation of new neural pathways and the consolidation of memories.

The intricate dance of synaptic connections and neurotransmitters is a key aspect of neural networks, and understanding these mechanisms has inspired the development of artificial neural networks, which mimic the behavior of biological neurons to process and learn from complex data.

## Mathematical Representation of a Neuron

![axon from a neuron](https://github.com/user-attachments/assets/62da7697-fc31-4670-a2ef-69c1ae4d2aa9)

Multiple inputs (x) are amplified or attenuated (product) by the synaptic weights (w) before being combined (summed) inside the cell body. The cell itself has a bias (b) that gets added to that resulting signal. This signal is then passed through an activation function (f) to determine if the signal will be passed on to other neurons (output). Activation functions in neural networks introduce non-linearity, enabling the network to learn complex patterns. Common activation functions include ReLU, Sigmoid, Tanh, and Softmax. The hyperbolic tangent (`tanh()`) provides a zero-centered output and smooth gradient and is often used in hidden layers of a neural net. Softmax is often used in the output layer of a neural net.

## Neural Networks

![output layer](https://github.com/user-attachments/assets/50033790-4164-4154-8062-aaeef0d56df6)

A neural network (NN), also known as an artificial neural network (ANN), is a computational model inspired by the structure and function of the human brain. It consists of interconnected neurons or nodes, organized into layers. 

* Input Layer: The first layer, which receives the input data. Each neuron in this layer corresponds to one feature of the input data.
* Hidden Layers: Intermediate layers between the input and output layers. They perform computations and extract features from the input. 
* Output Layer: The final layer, which produces the output of the network. The number of neurons in this layer corresponds to the number of desired output values.

### How a Neural Network Works

1. Forward Propagation
- Input data is fed into the input layer.
- The data is then passed through each layer, from input to hidden to output.
- At each neuron, the input data is multiplied by the corresponding weights, added to the bias, and passed through the activation function to produce the output.
- This process continues until the data reaches the output layer, producing the final output of the network.

2. Loss Function
- A function that measures the difference between the predicted output and the actual target values.
- Common loss functions include Mean Squared Error (MSE) for regression tasks and Cross-Entropy Loss for classification tasks.

3. Backpropagation
- The process of adjusting weights and biases to minimize the loss.
- Involves calculating the gradient of the loss function with respect to each weight and bias using the chain rule.
- The gradients are then used to update the weights and biases in the opposite direction of the gradient, a process known as gradient descent.

4. Training
- The process of repeatedly performing forward propagation and backpropagation over many iterations, adjusting the weights and biases each time to minimize the loss.
- Training continues until the loss converges to a minimum value or a specified number of iterations (epochs) is reached.


## Transformer Architecture

Building upon the biological and mathematical representation of the neuron, the Transformer architecture has emerged as a game-changer in the field of natural language processing. The transformer has given rise to the GenAI movement, a new era of artificial intelligence that is transforming industries and redefining the boundaries of human-machine collaboration.

<img width="706" alt="Transformers" src="https://github.com/user-attachments/assets/f03692ed-7b3b-484f-b41b-b221376cd5a0">

Source : https://www.coursera.org/learn/generative-ai-with-llms

The Transformer architecture was first introduced in the groundbreaking paper "[Attention is All You Need](https://arxiv.org/pdf/1706.03762v1)" by Vaswani et al. in 2017. This seminal work proposed a novel approach to sequence-to-sequence learning, which revolutionized the field of natural language processing (NLP) and beyond. The authors challenged the traditional encoder-decoder architecture, which relied on recurrent neural networks (RNNs) or convolutional neural networks (CNNs) to process sequential data. Instead, they proposed a purely attention-based model, where the encoder and decoder are composed of identical layers, and the attention mechanism is used to weigh the importance of different input elements when computing the output.

<img width="485" alt="image" src="https://github.com/user-attachments/assets/d1a81768-1a62-4d86-b48b-51c27ca80aa7">

The Transformer architecture relies on self-attention, a mechanism that allows the model to attend to different parts of the input sequence simultaneously and weigh their importance. This is achieved through a series of linear transformations, which compute the attention weights, and a softmax function, which normalizes these weights to ensure they sum to 1. The attention weights are then used to compute the weighted sum of the input elements, which is used as input to the next layer. 

<img width="378" alt="image" src="https://github.com/user-attachments/assets/dd43c2c1-b420-46e6-9feb-c0f84f50ea9c">

This process is repeated multiple times, allowing the model to capture long-range dependencies and contextual relationships in the input sequence. The Transformer architecture has since become a cornerstone of modern NLP, and its variants have been applied to a wide range of tasks, including machine translation, text classification, and question answering.

![animal_](https://github.com/user-attachments/assets/20aeade6-b261-4f82-a818-bf2ed005dd6e)

<img width="800" alt="image" src="https://github.com/user-attachments/assets/c5ff56ca-f985-4c92-9588-c845b05fbf7f">

Source: Visualizing Attention, a Transformer's Heart - https://www.3blue1brown.com/lessons/attention

## Large Language Models

You have likely used ChatGPT and interacted with other Large language models (LLMs) that provide a very natural and human conversational interface. They are impressive and are at the root of the current Generative AI investment and excitement. But how did we get here? What is under the hood of these human-like conversational wonders?

First, if we look back, we see the precursors of LLMs. After the first experiments with neural networks was the development of recurrent neural networks (RNNs) and long short-term memory (LSTM) networks. They were capable of processing sequential data, such as text. However, these early models were limited in their ability to capture long-range dependencies and contextual relationships in language.

The turning point came with the introduction of the Transformer architecture, which, as we discussed earlier. This new model relies on self-attention mechanisms to weigh the importance of different input elements. This allowed for the development of more powerful and efficient language models, which could process and generate large amounts of text.

However, that alone would not have been enough to get to the current state of chatbots we see today.  One of the key factors that contributed to the emergence of LLMs was the availability of extremely large-scale datasets, such as the Common Crawl corpus, which contains over 10 billion web pages. These datasets provided the necessary training data for LLMs to learn from and improve their language understanding and generation capabilities.

The first large language model, BERT (Bidirectional Encoder Representations from Transformers), was introduced in 2018 by Google researchers. BERT was trained on a massive dataset of 3.3 billion words and achieved state-of-the-art results on a range of NLP tasks, including question answering, sentiment analysis, and language translation. Since then, a flurry of LLMs have been developed, including RoBERTa, XLNet, T5, and GPT each with its own unique architecture and training objectives.  These models have been shown to be capable of generating coherent and contextually relevant text, and have been applied to a wide range of applications, including chatbots, language translation, and text summarization.

![image](https://github.com/user-attachments/assets/f722b1ba-4660-4782-8ece-aa422bea8a7c)

### Parameters (Weights and Biases)

Parameters in LLMs are the adjustable values that are learned during the training process. These parameters are used to weight the connections between different components of the model, such as the input and output layers, and are adjusted to minimize the difference between the model's predictions and the true labels. Referring back to the biological example, parameters can be thought of as the strength of the synaptic connections between neurons (w). Just as the strength of a synaptic connection determines the likelihood of a neuron firing in response to a stimulus (f), the parameters in an LLM determine the likelihood of the model producing a particular output given a particular input.

Mathematically, parameters can be thought of as the coefficients (w) of a linear combination of inputs (x). In a neural network, each neuron receives multiple inputs (x), and the output of the neuron is a linear combination of these inputs, weighted by the parameters. The parameters are adjusted during training to minimize the error between the model's predictions and the true labels.

### Backpropagation (Learning)

The parameters (weights) of LLMs are trained through a process called backpropagation, which involves computing the _gradient_ of the _loss function_ with respect to each parameter and adjusting the parameter values accordingly. This process is repeated multiple times, with the model learning to adjust its parameters to minimize the error between its predictions and the desired target (training data).

The number of parameters in an LLM is typically measured in millions or even billions, and is a key factor in determining the model's capacity to learn and generalize. The more parameters a model has, the more complex the relationships it can learn to represent, but the more prone it is to overfitting and the more computationally expensive it is to train.

> Overfitting occurs when the model essentially just memorizes the target data rather than learn the complex patterns (ideas, reasoning, logic, associations) that fit the target data. This can happen when the model has too many parameters, or when the training data is too small or noisy. As a result, the model becomes overly specialized to the training data and fails to generalize well to new data.

Mathematically, the parameters can be thought of as the weights and biases of the neuron. The weights (w) determine the strength of the connection between the input (x) and the output (y), while the bias (b) determines the threshold above which the neuron fires. The parameters are adjusted during training to minimize the error between the model's predictions and the training target.

Here's a simple example to illustrate this:

Suppose we have a neuron with two inputs, x1 and x2, and a single output, y. The output of the neuron is a linear combination of the inputs, weighted by the parameters w1 and w2, and biased by the parameter b:

    y = w1*x1 + w2*x2 + b

During training, the parameters w1, w2, and b are adjusted to minimize the error between the model's predictions and the true labels. The parameters are learned through backpropagation, which involves computing the gradient of the loss function with respect to each parameter and adjusting the parameter values accordingly. For LLMs, the parameters are typically learned through a process called _stochastic gradient descent (SGD)_, which involves computing the gradient of the loss function with respect to each parameter and adjusting the parameter values accordingly. The parameters are adjusted multiple times, with the model learning to adjust its parameters to minimize the error between its predictions and the training target.

### Softmax

Softmax is a mathematical function that is commonly used in machine learning and neural networks to normalize the output of a model, particularly when the output is a probability distribution over multiple classes. The output of a layer is typically a vector of values, where each value represents the model's confidence in a particular class. However, these values are not necessarily probabilities, as they can be negative or greater than 1.

Softmax is a function that takes a vector of values as input and returns a vector of probabilities, where each probability is a value between 0 and 1. The softmax function is defined as follows:

    softmax(x) = exp(x) / Σ exp(x)

where x is the input vector, exp(x) is the exponential function applied to each element of x, and Σ exp(x) is the sum of the exponential function applied to each element of x.

The softmax function has several key properties that make it useful in machine learning:

1. **Normalization**: The softmax function normalizes the output of a model to ensure that the probabilities sum to 1. This is important because probabilities must be non-negative and sum to 1.
2. **Non-negativity**: The softmax function ensures that the output values are non-negative, which is a requirement for probabilities.
3. **Differentiability**: The softmax function is differentiable, which is important for training neural networks using backpropagation.
4. **Monotonicity**: The softmax function is monotonic, meaning that if the input values increase, the output probabilities will also increase.

In the context of a neural network, the softmax function is often used as the final layer, where the output of the network is a probability distribution over multiple classes. The softmax function is used to normalize the output of the network, ensuring that the probabilities sum to 1 and are non-negative.

Here's an example to illustrate the softmax function:

Suppose we have a neural network that outputs the following values:

    x = [2.5, 1.2, 3.8]

To apply the softmax function, we first compute the exponential function for each element of x:

    exp(x) = [exp(2.5), exp(1.2), exp(3.8)]

    = [12.18, 3.32, 43.85]

Next, we compute the sum of the exponential function applied to each element of x:

    Σ exp(x) = 12.18 + 3.32 + 43.85 = 59.35

Finally, we apply the softmax function to get the normalized probabilities:

    softmax(x) = exp(x) / Σ exp(x)

    = [12.18 / 59.35, 3.32 / 59.35, 43.85 / 59.35]

    = [0.205, 0.056, 0.739]

The resulting probabilities sum to 1 and are non-negative, which is a requirement for probabilities.

### Loss Function

The loss function, also known as the cost function or objective function, is a mathematical function that measures the difference between the model's predictions and the actual values. It is a key component of the machine learning process, as it helps to evaluate the performance of the model and guide the optimization process.

The loss function is typically defined as a function of the model's predictions and the actual values, and it is used to calculate the error or difference between the two. The goal of the loss function is to minimize the error or difference between the model's predictions and the actual values.

Common types of loss functions include:

1. **Mean Squared Error (MSE)**: This loss function calculates the average squared difference between the model's predictions and the actual values.
2. **Mean Absolute Error (MAE)**: This loss function calculates the average absolute difference between the model's predictions and the actual values.
3. **Cross-Entropy Loss**: This loss function is commonly used in classification problems, and it calculates the difference between the model's predictions and the actual labels.
4. **Binary Cross-Entropy Loss**: This loss function is a variant of the cross-entropy loss function, and it is used in binary classification problems.
5. **Categorical Cross-Entropy Loss**: This loss function is a variant of the cross-entropy loss function, and it is used in multi-class classification problems.

The loss function is typically used in conjunction with an optimization algorithm, such as stochastic gradient descent (SGD), to minimize the error or difference between the model's predictions and the actual values.

Here is an example of a loss function in Python:
```python
import numpy as np

def mean_squared_error(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)
```
In this example, the `mean_squared_error` function calculates the mean squared difference between the model's predictions (`y_pred`) and the actual values (`y_true`).

The loss function is an important component of the machine learning process, as it helps to evaluate the performance of the model and guide the optimization process. By minimizing the loss function, the model can learn to make accurate predictions and improve its performance over time.

Here are some key properties of the loss function:

1. **Differentiability**: The loss function should be differentiable with respect to the model's parameters, so that the optimization algorithm can compute the gradients and update the parameters.
2. **Non-negativity**: The loss function should be non-negative, so that the model can learn to minimize the error or difference between the predictions and the actual values.
3. **Zero at the optimal solution**: The loss function should be zero at the optimal solution, so that the model can learn to make accurate predictions and minimize the error or difference between the predictions and the actual values.

By choosing the right loss function and optimizing it using an optimization algorithm, the model can learn to make accurate predictions and improve its performance over time.

### Dropout

A Dropout layer is a regularization technique used in training neural networks to prevent overfitting. It was introduced by Geoffrey Hinton and his collaborators in 2012. Dropout works by randomly “dropping out” (i.e., setting to zero) a fraction of the neurons during each forward pass of the training process. This forces the network to learn more robust features that are not reliant on specific neurons, thereby improving the generalization ability of the model.

<img width="401" alt="image" src="https://github.com/user-attachments/assets/b2b4f2ba-7479-48fe-8408-bf2998ece7f4">

https://www.cs.toronto.edu/~rsalakhu/papers/srivastava14a.pdf

### Temperature

Temperature is a hyperparameter in large language models (LLMs) that controls the level of randomness or uncertainty in the model's output. It is a key component in the process of generating text, and it plays a crucial role in determining the quality and diversity of the generated text. In LLMs, temperature is used to control the softmax function, which as we described above is a mathematical function that maps the model's output to a probability distribution over the possible output tokens. The softmax function is used to normalize the output of the model, ensuring that the probabilities sum to 1 and are non-negative.

When the temperature is high, the softmax function becomes more uniform, meaning that the probabilities of all output tokens are more similar. This results in a more random and diverse output, as the model is more likely to generate tokens that are not the most likely ones. 

On the other hand, when the temperature is low, the softmax function becomes more peaked, meaning that the probabilities of the most likely output tokens are much higher than the others. This results in a more deterministic output, as the model is more likely to generate the most likely tokens. In other words, temperature controls the trade-off between randomness and determinism in the model's output. A high temperature leads to more randomness and diversity, while a low temperature leads to more determinism and coherence.

Here's a simple example to illustrate how temperature works:

Suppose we have a language model that is trained to generate text, and it outputs the following probabilities for the next token:

| Token | Probability |
| --- | --- |
| Apple | 0.001 |
| Banana | 0.002 |
| Cake | 0.400 |
| Donut | 0.012 |

If the temperature is high (e.g., 1.0), the softmax function will output the following probabilities:

| Token | Probability |
| --- | --- |
| Apple | 0.25 |
| Banana | 0.25 |
| Cake | 0.25 |
| Donut | 0.25 |

As you can see, the probabilities are more uniform, and the model is more likely to generate any of the four tokens. On the other hand, if the temperature is low (e.g., 0.1), the softmax function will output the following probabilities:

| Token | Probability |
| --- | --- |
| Apple | 0.040 |
| Banana | 0.080 |
| Cake | 0.150 |
| Donut | 0.120 |

As you can see, the probabilities are more peaked, and the model is more likely to generate token Cake.

<img width="724" alt="Generative config - temperature" src="https://github.com/user-attachments/assets/10fe64f3-e234-4aa7-a1d6-44ed4c563352">

To sum it up, temperature is a hyperparameter in LLMs that controls the level of randomness or uncertainty in the model's output. A high temperature leads to more randomness and diversity, while a low temperature leads to more determinism and coherence.



## References

* [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) by Andrej Karpathy
* Stanford University [CS231n:](https://cs231n.github.io/convolutional-networks/) Deep Learning for Computer Vision
* [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) by [Jay Alammar](https://jalammar.github.io/)
* [Introduction to LLMs and Generative AI](ttps://www.coursera.org/learn/generative-ai-with-llms) by Coursera

## Illustrations

<img width="640" alt="image" src="https://github.com/user-attachments/assets/0e843fe1-a331-4330-b349-025dce1a34a0">

<img width="532" alt="image" src="https://github.com/user-attachments/assets/bb90fbe5-78ec-45b3-9678-6a95c9baa386">

<img width="640" alt="image" src="https://github.com/user-attachments/assets/3d5cf1b7-83ce-47f0-9d2d-707338dc124f">

<img width="640" alt="image" src="https://github.com/user-attachments/assets/a67d80b6-8add-46a5-a269-267e0f3c68f1">

<img width="660" alt="image" src="https://github.com/user-attachments/assets/0aa041d2-b955-4899-b843-493ba191805f">

Source: https://arxiv.org/pdf/2005.14165

## Example Training Runs

<img width="572" alt="image" src="https://github.com/user-attachments/assets/83ef87d4-ad8d-43d9-aabe-5e52a66fc9ac">

<img width="572" alt="image" src="https://github.com/user-attachments/assets/927e2cc2-c1a3-4472-8a83-fb3d5b410dcb">

<img width="579" alt="image" src="https://github.com/user-attachments/assets/9ceabbf0-8690-444a-ad63-d4abd420b40f">

![image](https://github.com/user-attachments/assets/943a26fb-3218-45ad-9152-9e9c4a810f6d)

