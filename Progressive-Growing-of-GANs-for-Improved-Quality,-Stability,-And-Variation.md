# Resources
* [arXiv](https://arxiv.org/abs/1710.10196)

# Abstract

* GAN 모델을 학습하는 새로운 방법론을 제시하였다.
    - Generator와 Discriminator를 점진적으로 성장시키는 것이다:<br />
    low resolution으로 시작하여서, 새로운 레이어를 더하는데 이 레이어는 학습이 진행됨에 따라서 매우 세세한 부분까지 모델한다.

* 이 방법은 학습 속도를 높이고 그것을 엄청하나게 안정화하였다. 그러면서도 전례없는 quality의 이미지를 생성해냈다.

* 생성된 이미지의 variation을 높이는 간단한 방법을 제안하였고, unsupervised CIFAR 10에서 8.80의 inception score를 달성하였다.

* 불건전한 generator와 discriminator 간의 경쟁을 막기 위한 몇가지의 implementation details을 describe했다.

* GAN results를 quality와 variation 측면에서 evaluating 하기 위한 새로운 metric을 제안하였다.


# 1. Introduction

* 최근 high-dimensional data distributions에서 novel samples을 생성하는 접근법에는 Variational autoencoders(VAE)와 Generative adversarial networks(GAN)이 두드러진다.

### strengths and weeknesses
* Autoregressive models: <br />
    - S: sharp images <br />
    - W: slow to evaluate and do not have latent representations.<br />

* VAEs: <br />
    - S: easy to train <br />
    - W: blurry

- VAEs: <br />
    - S: sharp images <br />
    - W: only in fairly small resolutions, somewhat limited variation and unstable training.

- training distribution과 generated distribution의 거리를 측정하면, 상당한 겹침이 있지 않는 이상 random한 방향으로 gradients가 향할 것이다.

### distance metric에 대한 discussion이 상당하다.
- Jensen-Shannon divergence, least squares, absolute deviation with margin, Wasserstein distance.
- 우리의 contributions은 이런 discussion에 대체로 일치한다. 주로 개선된 Wasserstein loss를 사용하지만 least-squares loss도로 실험한다.

### 고해상도 이미지 생성의 어려움

- Discriminator가 판별하기 쉽다.
- memory 문제 때문에 smaller minibatches를 사용할 수밖에 없다.(training stability를 compromise한다.)
    - 우리의 핵심 insight는 저해상도 이미지부터 시작해서 고해상도의 디테일을 만들어내는 새로운 레이어를 추가하는 것이다.
    - 이는 training 속도를 높이고, 고해상도에서 stability를 증가시킨다.

### Quality? Variation?

- 통념은 Quality와 Variation은 tradeoff 관계에 있다는 것이다. 하지만 이는 도전 받고 있다.
- 우리는 Variation을 높이기 위한 방법을 뒤에서 설명할 것이다.
- 그리고 quality와 variation을 평가하기 위한 metric을 제안할 것이다.

### initialization

- 네트워크 initialization에서의 미묘한 수정에 대해서 논할 것이다.
- mode collapses가 매우 빨리 나타나는 것을 관찰했다. 이는 Discriminator가 overshoots 하여서 gradients가 exaggerate될 때 일어난다. 그리고 이는 양 네트워크에서 signal magnitudes가 상승된 곳에서  unhealthy competition을 일으킨다.
- 우리는 그래서 이를 막기 위한 mechanism을 제안한다.

# 2. Progressive Growing of GANs

structure img

- 우리의 주요 공현은 저해상도 이미지부터 점진적으로 학습을 한다는 것이다.
- 이는 처음에 이미지의 large-scale structure를 찾고 increasingly finer scale detail로 attention을 옮긴다는 것이다. (동시에 배우는 것 대신에)

figure2 img

- 우리는 서로의 미러 이미지이고 동시에 성장하는 Generator와 Discriminator networks를 사용한다.
- 모든 레이어는 trainable하다.
- 새로운 layers가 추가되면 우리는 그것이 smoothly fade in 되도록 한다.
    - 이미 잘 훈련된 저해상도 layers에 갑작스러운 충격을 주지 않도록 하기 위함이다.

### Progressive training의 이점

- 안정적이다. (적은 class information과 modes가 있기 때문이다)
- latent vectors에서 1024 x 1024로 가는 것보다 훨씬 간단한 질문을 계속 하는 것이다.
    - Chen & Koltun (2017)
- 실제로 이것은 training을 우리가 WGAN-GP loss와 심지어 LSGAN loss를 이용해서 믿음직한 megapixel-scale 이미지를 합성할 수 있을 정도로 충분히 안정화시켰다.

- 훈련 시간이 줄어들었다.
    - 대부분의 iterations이 저해상도에서 이루어지기 때문에 같은 quality가 2-6배 정도 빠르게 얻어졌다.

- 연관된 연구들에 대한 것은 논문으로 대체하겠습니다. 읽어보실 분은 읽어보세요.
    > The idea of growing GANs progressively is related to the work of Wang et al. (2017), who use multiple discriminators that operate on different spatial resolutions. That work in turn is motivated by Durugkar et al. (2016) who use one generator and multiple discriminators concurrently, and Ghosh et al. (2017) who do the opposite with multiple generators and one discriminator. Hierarchical GANs (Denton et al., 2015; Huang et al., 2016; Zhang et al., 2017) define a generator and discriminator for each level of an image pyramid. These methods build on the same observation as our work – that the complex mapping from latents to high-resolution images is easier to learn in steps – but the crucial difference is that we have only a single GAN instead of a hierarchy of them. In contrast to early work on adaptively growing networks, e.g., growing neural gas (Fritzke, 1995) and neuro evolution of augmenting topologies (Stanley & Miikkulainen, 2002) that grow networks greedily, we simply defer the introduction of pre-configured layers. In that sense our approach resembles layer-wise training of autoencoders (Bengio et al., 2007).

# 3. Increasing variation using minibatch standard deviation

- GAN들은 트레이닝 데이터에서 발견되는 variation of subset 만을 포착하는 경향을 가지고 있다.
    - 이에 대한 해결책으로 "minibatch discrimination"이 제안되었다.
    - 그들은 feature의 statistics를 계산하는데 individual images들뿐만 아니라 minibatch들로부터도 계산을 한다.
    - 이는 생성된 이미지들와 훈련 이미지들의 미니배치들이 비슷한 statistics를 따르게 한다.
    - 이것은 minibatch layer를 Discriminator의 끝부분에 추가함으로써 구현된다. minibatch layer는 input activationd을 array of statistics로 투사하는 large tensor를 배운다.
    - 각각의 미니배치 속의 example들을 위한 a separate set of statistics는 생성되고 이것은 layer의 output에 concatenate 된다. 그럼으로써 Discriminator는 statistics를 내부적으로 사용할 수 있게 된다.

- 우리는 이 과정을 variation을 높이면서도 엄청나게 단순화시켰다.

- neither learnable params nor new hyperparams.
1. minibatch에서 각 spatial location 안의 각 features의 standard deviation을 계산했다.
2. 모든 features와 spatial locations에서의 estimates들을 average해서 single value로 만들었다.
3. 이 값을 복제하여서 모든 spatial locations와 minibatch에 concatenate한다. 하나의 (constant) feature map을 만들어내는 것이다.
4. 이 layer는 discriminator의 어느 곳이든 삽입될 수 있지만 끝 쪽에 넣는 것이 최선이라는 것을 발견했다.

- 아래와 같은 방법들이 또 있는데 우리보다 더 variation을 높일 수도 있다는 것을 인정한다. 뒤에서 다루겠다.
>  Alternative solutions to the variation problem include unrolling the discriminator (Metz et al., 2016) to regularize its updates, and a “repelling regularizer” (Zhao et al., 2017) that adds a new loss term to the generator, trying to encourage it to orthogonalize the feature vectors in a minibatch. The multiple generators of Ghosh et al. (2017) also serve a similar goal. We acknowledge that these solutions may increase the variation even more than our solution – or possibly be orthogonal to it – but leave a detailed comparison to a later time.



&nbsp; first model- conditional DCGAN, second model- unconditional Wasserstein GAN with gradient penalty.
* celebA: <br/>
&nbsp; unconditional DCGAN
* CIFAR-10: <br />
&nbsp; Auxiliary Classifier Wasserstein GAN with gradient penalty(ACWGANGP)


# 7. BASELINES

* "ignore" baseline: A crude baseline is to **ignore that any measurement happened at all**.
* "stronger" baseline: If the measurement functions <img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/f_theta.PNG?raw=true" width="3%" height="3%"> were invertible, and we observed <img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/theta_i.PNG?raw=true" width="3%" height="3%"> for each measurement y_i in our dataset, we could just invert the functions to objain full-samples <br />
&nbsp;<img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/invert.PNG?raw=true" width="20%" height="20%"><br/>
1) We may not observe <img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/invert.PNG?raw=true" width="20%" height="20%">
2) Functions may not be invertible.

<img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/results_0.PNG?raw=true" width="100%" height="100%">


<img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/results_1.PNG?raw=true" width="100%" height="100%">


# 8. Qualitative Results

자세한 설명은 논문으로 대체하겠습니다.
<img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/results_2.PNG?raw=true" width="100%" height="100%">

# 9. Quantitative Results

자세한 설명은 논문으로 대체하겠습니다.
<img src="https://github.com/Deepest-Project/Greedy-Survey/blob/ys/Papers/Ambient%20GAN/results_3.PNG?raw=true" width="100%" height="100%">


