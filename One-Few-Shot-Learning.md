# 定义
- few shot learning：属于迁移学习，大部分方法属于meta learning。
- meta learning：  
![image](https://user-images.githubusercontent.com/11147163/94559902-7e298e00-0294-11eb-8353-b026b9e27ff4.png)
- transfer learning/finetune：通过训练一系列任务（大数据量）来学习知识，将知识转移到同一domain的任务（小数据量）上。
- self supervised learning：

# 思路
- 加一些先验知识

# data-augmentation based
- 对有限的数据增强来丰富先验知识。
## [LaSO: Label-Set Operations networks for multi-label few-shot learning](https://blog.csdn.net/qq_30146937/article/details/105809690)
## Recognition by Shrinking and Hallucinating Features
- [笔记1](https://blog.csdn.net/qq_36104364/article/details/107534841)
- [笔记2](https://blog.csdn.net/qq_36104364/article/details/106121741)
##  [Learning via Saliency-guided Hallucination](https://blog.csdn.net/qq_36104364/article/details/106523254)
## [Low-Shot Learning from Imaginary Data](https://blog.csdn.net/qq_36104364/article/details/106590394)
## A Maximum-Entropy Patch Sampler
## [Image Deformation Meta-Networks](https://www.pianshen.com/article/38101316094/)

# embedding(metric-learning) based
- 将数据转移到低维embedding空间，根据其embedding的距离来分类。
# meta-optimization based
- 更佳初始化
# semantic-based
- 有限数据的语义信息和先验知识一起使用。