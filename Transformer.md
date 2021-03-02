# 编解码任务
# seq2seq
## 基础seq2seq
## 基于attention的seq2seq（senet）
![image](https://user-images.githubusercontent.com/11147163/109592418-3613dd80-7b4a-11eb-9ef0-f18be044821d.png)
- 解码阶段会将第一个开启解码标志<START>(也就是Q)与编码器的每一个时间步的隐含状态(一系列Key和Value)进行点乘计算相似性得到每一时间步的相似性分数，然后通过softmax转化为概率分布，然后将概率分布和对应位置向量进行加权求和得到新的上下文向量，最后输入解码器中进行解码输出。
- 优点：
  - 在没有attention时候，不同解码阶段都仅仅利用了同一个编码层的最后一个隐含输出，加入attention后可以通过在每个解码时间步输入的都是不同的上下文向量。注意力显著提高了机器翻译性能。
  - 注意力允许解码器以不同程度的权重利用到编码器的所有信息，可以绕过瓶颈。
  - 通过检查注意力分布，可以看到解码器在关注什么，可解释性强。
# Transformer
- Motivation：
  - 不管是采用RNN、LSTM还是GRU都不利于并行训练和推理，因为相关算法只能从左向右依次计算或者从右向左依次计算
  - 长依赖信息丢失问题，顺序计算过程中信息会丢失，虽然LSTM号称有缓解，但是无法彻底解决
- 结构：
  ![image](https://user-images.githubusercontent.com/11147163/109592654-9276fd00-7b4a-11eb-957d-1974b97a57f4.png)
- 前向：
  - 输入：N×1
  - embedding：
    - 输入Lembedding：N×k_1。假设统计后发现待翻译句子最长是10个单词，那么编码器输入是10x512，额外填充的512维向量可以采用固定的标志编码得到。
    - 位置embedding：由于transformer内部没有类似RNN的循环结构，没有捕捉顺序序列的能力。position encoding向量表示两个单词i和j之间的距离。
      - 网络自己学习：pos_embedding = nn.Parameter(torch.randn(bs, N, 512))
      - 定义规则（sin-cos规则）：
        - 方法：pos即0~N，i是0-511。将向量的512维度切分为奇数行和偶数行，偶数行采用sin函数编码，奇数行采用cos函数编码，然后按照原始行号拼接。能够扩展到未知的序列长度。
        - 图示：
        ![image](https://user-images.githubusercontent.com/11147163/109593451-f51cc880-7b4b-11eb-9b18-050a2f66f40f.png)
        - why work：
        sin和cos的如下特性：
        ![image](https://user-images.githubusercontent.com/11147163/109596573-7e82c980-7b51-11eb-9f50-fb5ae7c2311e.png)
        ![image](https://user-images.githubusercontent.com/11147163/109596667-ab36e100-7b51-11eb-9735-47143bb60966.png)
        假设k=1，那么下一个位置的编码向量可以由前面的编码向量线性表示，等价于以一种非常容易学会的方式告诉了网络单词之间的绝对位置，让模型能够轻松学习到相对位置信息。