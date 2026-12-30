---
title: Rendering 3D Fractals by Sphere Tracing
date: 2026-12-24T00:00:00+09:00
cover:
    image: images/mandelbulb/power_08.png
    alt: A path-traced Mandelbulb
    relative: true
    hiddenInSingle: true
params:
    math: true
    styles:
        - src/viewer.css
    scripts:
        - src/2d/viewer.js
        - src/3d/viewer.js
---

<img class="teaser" src="images/mandelbulb/power_08.png" alt="A path-traced Mandelbulb" width="3840" height="2160" />

**_This is a revised version of a blog post from 2020. The formulation of the distance estimation is the same, but the pictures are now rendered by path tracing._**

Today I want to sort out, in my own way, how to render the Mandelbulb, a fractal with an unbelievably complex shape that comes out of very simple logic. The picture above is the Mandelbulb rendered offline by path tracing, with the distance estimation that this post explains. I went through quite a lot of papers and implementations to get to this picture, but very few of them explain the rendering in terms of both the principle and the implementation. So in this post, I try to get an intuitive feel for the principles behind the fractals, and actually render them in WebGL.

## Julia Set / Mandelbrot Set

The Mandelbulb has its origin in the Julia set and the Mandelbrot set, which are sets of points on the complex plane that satisfy a certain property. Given a complex function

$$
\begin{align}
f_{c}(w) = w^{2} + c \label{iteration}
\end{align}
$$

and writing $f_{c}^{n}$ for $f_{c}$ applied $n$ times, the (filled) Julia set $\mathcal{J}_{c}$ and the Mandelbrot set $\mathcal{M}$ are defined as follows.

$$
\begin{align}
\mathcal{J}_{c} = \{w \in \mathbb{C} \mid \sup_{n} |f_{c}^{n}(w)| < \infty\} \label{julia_set}
\end{align}
$$

$$
\begin{align}
\mathcal{M} = \{c \in \mathbb{C} \mid \sup_{n} |f_{c}^{n}(w)| < \infty, \partial_{w} f_{c}(w) = 0\} \label{mandelbrot_set}
\end{align}
$$

These are popular fractals, and I think many people have seen pictures like the ones below. Here a GLSL fragment shader takes each pixel as $w$ for the Julia set and as $c$ for the Mandelbrot set, and colors it by whether $w \in \mathcal{J}_{c}$ or $c \in \mathcal{M}$ holds (strictly speaking, it uses the distance estimation described later, but the idea is the same). You can see the same patterns come up again in the details, no matter how far you zoom in.

### Julia Set

<div class="viewer" data-dimension="2" data-fractal="julia"></div>

### Mandelbrot Set

<div class="viewer" data-dimension="2" data-fractal="mandelbrot"></div>

Now, let us think about how to take the Julia set and the Mandelbrot set from the complex plane to three dimensions. There is no such thing as a three-dimensional number, so we extend the Julia set and the Mandelbrot set to quaternions instead, and slice them with a hyperplane. That should give us a three-dimensional Julia set and Mandelbrot set.

Unlike the two-dimensional case, though, it is not practical to test every point in three dimensions against Eqs. $\eqref{julia_set}$ and $\eqref{mandelbrot_set}$. Rendering in three dimensions basically comes down to computing surface normals, so we consider the problem of finding the intersection of a ray shot from a pixel and the boundary of the Julia set or the Mandelbrot set. Once we have the intersection and the normal, we can shade it any way we like.

## Sphere Tracing

The intersection of a line and the Julia set or the Mandelbrot set cannot be found analytically. But there is an algorithm that finds the intersection if we know the shortest distance from a point to the set. It is called sphere tracing[^hart1996], and it is used to render implicit surfaces given by a signed distance function (SDF), a function that takes a point in three dimensions and returns the shortest distance from it to the object.

<figure class="align-center">
<img src="figures/sphere_tracing.svg" alt="A ray marched to a surface by spheres that touch the surfaces" width="648" height="292" />
<figcaption>

Illustration of the sphere tracing algorithm (adapted from Keinert et al.[^keinert2014])

</figcaption>
</figure>

The idea is very simple. If we know the shortest distance to the object, the sphere with that radius is guaranteed to contain no object. So the ray can move forward by that radius without hitting anything. We repeat this, and when the SDF converges to $0$, we take the ray as having hit the object, and that point as the intersection.

```glsl
for (int i = 0; i < numIterations; ++i) {
    float distance = sdf(ray.position);
    ray.position += ray.direction * distance;
    if (abs(distance) < tolerance) break;
}
```

Once we have the intersection, the normal is easy. For an SDF $f$, the set $\{p \mid f(p) = 0\}$ is an implicit representation of the surface, and the gradient $\nabla f$ of an implicit function is the normal, so we can get the normal by finite differences or automatic differentiation. In other words, if we knew the SDF of the Julia set and the Mandelbrot set, sphere tracing alone would render them. Unfortunately, no way to compute it analytically is known. The key point here, though, is that sphere tracing does not need an exact SDF. All it needs is not to pass through the object without noticing, so a lower bound of the distance to the object is enough to do sphere tracing, setting performance aside.

## Distance Estimation

What sphere tracing needs is a lower bound of the distance from a point $w$ outside the Julia set or the Mandelbrot set to the set. In this section, we see step by step where that lower bound comes from. We work with the Julia set, but the same conclusion holds for the Mandelbrot set. Note that everything here happens on the complex plane. How far the lower bound proved here carries over to the quaternion Mandelbrot set, the quaternion Julia set, and the Mandelbulb is what the later sections look at, one by one.

### Conjugacy

The Julia set $\mathcal{J}_{c}$ was the set of points that do not escape to infinity when we apply $f_{c}$ again and again. Put the other way around, a point $w \notin \mathcal{J}_{c}$ outside the set flies off to infinity when we apply $f_{c}$ again and again.

$$
\begin{align}
\forall w \notin \mathcal{J}_{c} : |f_{c}^{n}(w)| \to \infty \quad (n \to \infty)
\end{align}
$$

Far away, $f_{c}$ behaves simply: it is almost “just squaring”.

$$
\begin{align}
f_{c}(w) = w^{2} + c = w^{2} \left( 1 + \frac{c}{w^{2}} \right) \sim w^{2} \quad (|w| \to \infty)
\end{align}
$$

In fact, when $\mathcal{J}_{c}$ is connected, it is known that a clever change of coordinates makes $f_{c}$ look exactly like squaring, not only far away but at every point outside the set[^douady1984]. That is, there is a map $\varphi$ that gives each point $w$ outside the set a new coordinate $v = \varphi(w)$ and satisfies the following two conditions.

$$
\begin{align}
\varphi(f_{c}(w)) = \varphi(w)^{2} \label{conjugacy}
\end{align}
$$

$$
\begin{align}
\varphi(w) \sim w \quad (|w| \to \infty) \label{normalization}
\end{align}
$$

Eq. $\eqref{conjugacy}$ says that applying $f_{c}$ once in the original coordinate ($w \mapsto w^{2} + c$) is plain squaring in the new coordinate ($v \mapsto v^{2}$). So $f_{c}$ takes $v = r e^{i \theta}$ to $v^{2} = r^{2} e^{2 i \theta}$: it only squares the radius and doubles the angle. All the complexity of the shape of the set is absorbed into the map $\varphi$. Eq. $\eqref{normalization}$ says that far away, where $f_{c}$ is almost squaring to begin with, there is no need to change the coordinate.

### Uniformization

Where do the points outside the set go in the new coordinate? Applying Eq. $\eqref{conjugacy}$ $n$ times gives

$$
\begin{align}
\varphi(f_{c}^{n}(w)) = \varphi(w)^{2^{n}}
\end{align}
$$

Taking the absolute value of both sides gives

$$
\begin{align}
|\varphi(f_{c}^{n}(w))| = |\varphi(w)|^{2^{n}}
\end{align}
$$

Since $w$ is outside the set, $|f_{c}^{n}(w)|$ goes to infinity. By Eq. $\eqref{normalization}$, the left-hand side goes to infinity too. The right-hand side goes to infinity only when $|\varphi(w)| > 1$. So every point outside the set is mapped to the outside of the unit circle.

$$
\begin{align}
|\varphi(w)| > 1 \quad (w \notin \mathcal{J}_{c})
\end{align}
$$

Conversely, every point $v$ outside the unit circle has exactly one $w$ that is mapped to it[^douady1984]. So in the new coordinate, the boundary of the Julia set becomes the unit circle $\{v \mid |v| = 1\}$.

<figure class="align-center">
<img src="figures/uniformization.svg" alt="Curves around a Julia set beside concentric circles around a disk" width="648" height="300" />
<figcaption>

Equipotential curves around a Julia set (left) are mapped onto concentric circles around the unit disk (right)

</figcaption>
</figure>

### Potential

Douady and Hubbard define a potential that measures how far a point is from the unit circle in the new coordinate[^douady1984].

$$
\begin{align}
G(w) = \log |\varphi(w)|
\end{align}
$$

Outside the set, $|\varphi(w)| > 1$, so $G(w) > 0$. As $w$ approaches the set, $|\varphi(w)| \to 1$, that is, $G(w) \to 0$.

It is hard to compute $\varphi$ itself, but $G$ can be computed as follows. First, take the absolute value of both sides of Eq. $\eqref{conjugacy}$.

$$
\begin{align}
|\varphi(f_{c}(w))| = |\varphi(w)|^{2}
\end{align}
$$

Take the logarithm of both sides.

$$
\begin{align}
\log |\varphi(f_{c}(w))| = 2 \log |\varphi(w)|
\end{align}
$$

By the definition of $G$,

$$
\begin{align}
G(f_{c}(w)) = 2 G(w)
\end{align}
$$

So each application of $f_{c}$ doubles the potential. Repeating this $n$ times gives

$$
\begin{align}
G(f_{c}^{n}(w)) = 2^{n} G(w)
\end{align}
$$

that is,

$$
\begin{align}
G(w) = \frac{1}{2^{n}} G(f_{c}^{n}(w))
\end{align}
$$

The left-hand side does not depend on $n$, so we can take the limit $n \to \infty$.

$$
\begin{align}
G(w)
& = \lim_{n \to \infty} \frac{1}{2^{n}} G(f_{c}^{n}(w)) \notag \\
& = \lim_{n \to \infty} \frac{1}{2^{n}} \log |\varphi(f_{c}^{n}(w))|
\end{align}
$$

As $n \to \infty$, $f_{c}^{n}(w)$ goes to infinity, so by Eq. $\eqref{normalization}$,

$$
\begin{align}
\log |\varphi(f_{c}^{n}(w))| \sim \log |f_{c}^{n}(w)| \quad (n \to \infty)
\end{align}
$$

Therefore,

$$
\begin{align}
G(w) = \lim_{n \to \infty} \frac{1}{2^{n}} \log |f_{c}^{n}(w)|
\end{align}
$$

There is no $\varphi$ on the right-hand side. We can compute the potential just by applying $f_{c}$ again and again. In practice, instead of the limit, we use the value $\widetilde{G}_{n}(w)$ at a large enough $n$ as an approximation of $G(w)$.

$$
\begin{align}
G(w) \approx \widetilde{G}_{n}(w) = \frac{1}{2^{n}} \log |f_{c}^{n}(w)|
\end{align}
$$

Note that the potential can be defined by the same formula even when $\mathcal{J}_{c}$ is not connected[^douady1984].

### Distance Bound

Now we can compute the potential $G$, but it only measures how far a point is from the set in its own way; it is not the distance itself. Here we derive from $G$ a lower bound of the distance $d(w)$ from a point $w$ to the boundary of $\mathcal{J}_{c}$.

$G$ is $0$ on the set. So if we approximate $G$ to first order around a point $w$ and find how far we have to go until it becomes $0$, we get an estimate of the distance to the set.

$$
\begin{align}
d(w) \approx \frac{G(w)}{|\nabla G(w)|}
\end{align}
$$

But this is only an estimate. If it is larger than the true distance, moving the ray by that much goes through the set. What sphere tracing needs is not an estimate but a lower bound.

This is where it matters that $\varphi$ is a conformal map (a one-to-one holomorphic map, which preserves angles). A conformal map cannot squash a disk into a disk smaller than $1 / 4$ of the product of the radius and the absolute value of the derivative at the center ([Koebe quarter theorem](https://en.wikipedia.org/wiki/Koebe_quarter_theorem)). Applying this to the inverse of $\varphi$ gives the following bounds of the distance $d(w)$[^barnsley1988].

$$
\begin{align}
\frac{\sinh G(w)}{2 e^{G(w)} |\nabla G(w)|} < d(w) < \frac{2 \sinh G(w)}{|\nabla G(w)|}
\end{align}
$$

Near the set, $G(w)$ is small, so $\sinh G(w) \approx G(w)$ and $e^{G(w)} \approx 1$, and the left-hand side ends up being half of the first-order estimate of the distance.

$$
\begin{align}
d(w) > \frac{G(w)}{2 |\nabla G(w)|}
\end{align}
$$

Finally, we write $G(w)$ and $|\nabla G(w)|$ with the iteration of $f_{c}$. For a large enough $n$, $G(w) \approx \widetilde{G}_{n}(w)$, and differentiating this with respect to $w$ gives an approximation of $|\nabla G(w)|$ too.

$$
\begin{align}
|\nabla G(w)| \approx |\nabla \widetilde{G}_{n}(w)| = \frac{1}{2^{n}} \frac{|\partial_{w} f_{c}^{n}(w)|}{|f_{c}^{n}(w)|}
\end{align}
$$

Putting these together, we get

$$
\begin{align}
d(w) > \frac{1}{2} \frac{|f_{c}^{n}(w)|}{|\partial_{w} f_{c}^{n}(w)|} \log |f_{c}^{n}(w)|
\end{align}
$$

Now we have a lower bound of the distance to the boundary of the Julia set $\mathcal{J}_{c}$, and can finally find the intersection by sphere tracing.

### Differentiated Recurrence Relation

The derivative $\partial_{w} f_{c}^{n}(w)$ in the lower bound can be computed along with $f_{c}^{n}(w)$ in the iteration. Differentiating both sides of $f_{c}^{n + 1}(w) = f_{c}^{n}(w)^{2} + c$ with respect to $w$ gives

$$
\begin{align}
\partial_{w} f_{c}^{n + 1}(w) = 2 f_{c}^{n}(w) \partial_{w} f_{c}^{n}(w) \label{julia_derivative}
\end{align}
$$

For the Mandelbrot set, a lower bound of essentially the same form holds[^dang2002]. The only difference is that the point in question is $c$, not $w$. So differentiating with respect to $c$ instead of $w$ gives

$$
\begin{align}
\partial_{c} f_{c}^{n + 1}(w) = 2 f_{c}^{n}(w) \partial_{c} f_{c}^{n}(w) + 1 \label{mandelbrot_derivative}
\end{align}
$$

## Quaternion Mandelbrot Set

Everything so far has been on the complex plane. Both the existence of $\varphi$ and the Koebe quarter theorem are results of complex analysis, so the lower bound above is proved only when $w, c$ are complex numbers. But the three-dimensional Julia set and Mandelbrot set come from replacing $w, c$ with quaternions. With quaternions, the only functions that can be differentiated in the same way as with complex numbers, as the limit of a difference quotient, are linear ones[^dang2002]; even $w^{2}$ cannot be differentiated in this sense. So following the proof for complex numbers is said to be “very difficult, if not impossible”[^dang2002].

The Mandelbrot set is an exception, though. For the Mandelbrot set, $w$ is fixed to the point that satisfies $\partial_{w} f_{c}(w) = 0$, that is, $0$, so the only things that show up in the iteration are $c$ and its products and sums. A quaternion commutes with itself, so products of numbers made only from $c$ commute. In other words, the iteration stays inside one complex plane that contains $c$, and Eq. $\eqref{mandelbrot_derivative}$ can be computed as it is with the quaternion product. In fact, the quaternion Mandelbrot set is the complex Mandelbrot set rotated around the real axis, and it has been shown that the lower bound for complex numbers holds as it is[^dang2002].

```glsl
vec4 qMul(vec4 q1, vec4 q2) {
    return vec4(q1.x * q2.x - dot(q1.yzw, q2.yzw), q1.yzw * q2.x + q2.yzw * q1.x + cross(q1.yzw, q2.yzw));
}

vec4 qPow(vec4 q, uint n) {
    vec4 p = vec4(1.0f, vec3(0.0f));
    for (uint i = 0u; i < n; ++i) {
        p = qMul(p, q);
    }
    return p;
}

// Reference: Yumei Dang et al., "Hypercomplex Iterations: Distance Estimation and Higher Dimensional Fractals", 2002
float sdfMandelbrot(Fractal fractal, vec4 w, vec4 c) {
    vec4 dw = vec4(0.0f, 0.0f, 0.0f, 0.0f);
    vec4 dc = vec4(1.0f, 0.0f, 0.0f, 0.0f);

    uint p = fractal.power;

    for (uint i = 0u; i < fractal.maxNumIterations; ++i) {
        vec4 wp = qPow(w, p - 1u);

        w = qMul(wp, w) + c;
        dw = qMul(wp, dw) * float(p) + dc;

        if (length(w) > fractal.escapeCriterion)
            break;
    }

    float r = length(w);

    return rDiv(r == 0.0f ? r : r * log(r), length(dw) * 2.0f);
}
```

## Quaternion Julia Set

For the Julia set, on the other hand, two quaternions show up in the iteration: the point in question $w$ and the constant $c$. These two do not commute in general, so we cannot use the results for complex numbers as they are, as we did for the Mandelbrot set. So what does the literature do?

### Formal Derivative

Hart et al.[^hart1989] use the lower bound for complex numbers as it is for the quaternion Julia set. Dang et al.[^dang2002] take the recurrence of the derivative, Eq. $\eqref{julia_derivative}$, and use it as it is with quaternions. They call the result, that is, the derivative $\partial_{w} f_{c}^{n}(w)$ we get by pretending that the quaternion product commutes, the formal derivative. Then, with a geometric argument that does not use the Koebe quarter theorem, they derive a lower bound of the form

$$
\begin{align}
d(w) > C \frac{|f_{c}^{n}(w)|}{|\partial_{w} f_{c}^{n}(w)|} \log |f_{c}^{n}(w)|
\end{align}
$$

with some positive constant $C$. However, they do not give a concrete value of $C$, like the $1 / 2$ for complex numbers.

To be honest, I could not fully understand this derivation by Dang et al. So below, I give my own intuitive interpretation of what the formal derivative computes. The formula we end up with is the same as in the literature.

First, take the absolute value of both sides of the recurrence for complex numbers.

$$
\begin{align}
|\partial_{w} f_{c}^{n + 1}(w)| = 2 |f_{c}^{n}(w)| |\partial_{w} f_{c}^{n}(w)| \label{julia_derivative_norm}
\end{align}
$$

Let us think about what this means. The derivative of a function $f$ is, properly speaking, the Jacobian matrix $D_{w} f(w)$, the matrix that approximates to first order how the output changes when the input moves by $\delta$.

$$
\begin{align}
f(w + \delta) \approx f(w) + D_{w} f(w) \delta
\end{align}
$$

If we see a complex function as a map from the plane to the plane, $D_{w} f(w)$ is a $2 \times 2$ matrix. But when $f$ is complex differentiable (holomorphic), the [Cauchy–Riemann equations](https://en.wikipedia.org/wiki/Cauchy%E2%80%93Riemann_equations) restrict it to the form

$$
\begin{align}
D_{w} f(w) = \begin{pmatrix} a & -b \\ b & a \end{pmatrix}
\end{align}
$$

Multiplying $\delta$ by this matrix is nothing but multiplying $\delta$ by the complex number $\partial_{w} f(w) = a + b i$. This is why the derivative of a complex function can be written as a single complex number instead of a matrix. From here on, we write $\partial$ for a derivative written as a single number, and $D$ for the Jacobian matrix. In this case, the stretch factor, the ratio of the change of the output to the change of the input, is

$$
\begin{align}
\frac{|D_{w} f(w) \delta|}{|\delta|} = \frac{|\partial_{w} f(w) \delta|}{|\delta|} = |\partial_{w} f(w)|
\end{align}
$$

and it does not depend on the direction of $\delta$. So $|\partial_{w} f(w)|$ is the stretch factor of the Jacobian matrix, and the recurrence in Eq. $\eqref{julia_derivative_norm}$ can be read as multiplying the stretch factor of one iteration, $2 |f_{c}^{n}(w)|$, at every iteration.

What about quaternions? Since $f_{c}(w + \delta) = w^{2} + w \delta + \delta w + \delta^{2} + c$, the Jacobian matrix is given by

$$
\begin{align}
D_{w} f_{c}(w) \delta = w \delta + \delta w
\end{align}
$$

The product does not commute, so this cannot be put together as $2 w \delta$, and the stretch factor depends on the direction of $\delta$. So we cannot plug the stretch factor into the recurrence as a single value, as we did for complex numbers.

So instead, we take the largest stretch factor, that is, the operator norm of the Jacobian matrix.

$$
\begin{align}
\| D_{w} f_{c}(w) \| = \max_{\delta \ne 0} \frac{|D_{w} f_{c}(w) \delta|}{|\delta|}
\end{align}
$$

For quaternions, $|w v| = |w| |v|$ holds, so for any $\delta$,

$$
\begin{align}
|D_{w} f_{c}(w) \delta| = |w \delta + \delta w| \le |w \delta| + |\delta w| = 2 |w| |\delta|
\end{align}
$$

with equality when $\delta = 1$. Therefore,

$$
\begin{align}
\| D_{w} f_{c}(w) \| = 2 |w|
\end{align}
$$

This has the same form as the stretch factor of one iteration for complex numbers. So when we formally apply the recurrence of the norm of the derivative to quaternions, its $2 |f_{c}^{n}(w)|$ can be read as the largest stretch factor of one iteration.

$$
\begin{align}
|\partial_{w} f_{c}^{n + 1}(w)| = \| D_{w} f_{c}(f_{c}^{n}(w)) \| |\partial_{w} f_{c}^{n}(w)| = 2 |f_{c}^{n}(w)| |\partial_{w} f_{c}^{n}(w)|
\end{align}
$$

This is nothing but the recurrence that the norm of the formal derivative satisfies, and the lower bound of the distance we end up with is the result of Dang et al. with $C = 1 / 2$.

$$
\begin{align}
d(w) > \frac{1}{2} \frac{|f_{c}^{n}(w)|}{|\partial_{w} f_{c}^{n}(w)|} \log |f_{c}^{n}(w)|
\end{align}
$$

As far as I know, no literature proves $C = 1 / 2$, but this value, carried over from the formula for complex numbers, is widely used in practice[^hart1989][^silva2021].

To sum up, for the distance to the quaternion Julia set, we use the recurrence for complex numbers as it is, reading the norm as the operator norm. The normal, which comes later, needs more than the stretch factor: it needs the Jacobian matrix itself. To compute it, I implemented forward-mode automatic differentiation with dual numbers.

```glsl
// Reference: Yumei Dang et al., "Hypercomplex Iterations: Distance Estimation and Higher Dimensional Fractals", 2002
float sdfJulia(Fractal fractal, vec4 w, vec4 c) {
    vec4 dw = vec4(1.0f, 0.0f, 0.0f, 0.0f);
    vec4 dc = vec4(0.0f, 0.0f, 0.0f, 0.0f);

    uint p = fractal.power;

    for (uint i = 0u; i < fractal.maxNumIterations; ++i) {
        vec4 wp = qPow(w, p - 1u);

        w = qMul(wp, w) + c;
        dw = qMul(wp, dw) * float(p) + dc;

        if (length(w) > fractal.escapeCriterion)
            break;
    }

    float r = length(w);

    return rDiv(r == 0.0f ? r : r * log(r), length(dw) * 2.0f);
}
```

## Mandelbulb

As it turns out, the Mandelbulb at the top of this post seems to be a geometric reinterpretation, made because the Mandelbrot set extended to four dimensions with quaternions, as above, does not look very interesting. Indeed, as you can see in the demos below, the Julia set looks intriguing, but the Mandelbrot set is a bit dull, maybe because of its symmetry.

So finally, let us extend the Mandelbrot set to the Mandelbulb. Look again at the process of the Mandelbrot set.

$$
\begin{align}
f_{c}(w) = w^{2} + c \tag{\ref{iteration}}
\end{align}
$$

Here $w$ is a complex number, so $w^{2}$ means squaring the distance from the origin and doubling the angle on the complex plane. Even though there is no three-dimensional number, what if $w$ is three-dimensional, and we read $w^{2}$ as squaring the distance from the origin and doubling the angles in three dimensions? This attempt worked, and the result, called the Mandelbulb[^white2009], became one of the popular fractals.

In practice, extending it to $f_{c}(w) = w^{p} + c$ as below gives even more interesting shapes.

$$
\begin{gather}
w^{p} = r^{p} (\cos(p \theta) \cos(p \phi), \cos(p \theta) \sin(p \phi), \sin(p \theta)) \notag \\
\text{where} \quad w = (x, y, z), \quad r = |w|, \quad \theta = \arcsin(z / r), \quad \phi = \arctan(y / x)
\end{gather}
$$

One thing to note here is that the $w^{p}$ of the Mandelbulb is not defined as a repeated product. In three dimensions, there is no algebra in which the length of a product is the product of the lengths, as there is for complex numbers and quaternions ([Hurwitz's theorem](<https://en.wikipedia.org/wiki/Hurwitz%27s_theorem_(composition_algebras)>)). $w^{p}$ only borrows the notation of a power for a map that raises the length to the $p$-th power and multiplies the angles by $p$. So neither the formal derivative, which is based on the rule for differentiating a product, nor the argument of Dang et al. behind it applies to the Mandelbulb. So, following Quilez[^quilez2013] and da Silva et al.[^silva2021], we take the norm of the recurrence of the Mandelbrot set, Eq. $\eqref{mandelbrot_derivative}$, replace the norm of the sum with the sum of the norms and the stretch factor $2 |f_{c}^{n}(w)|$ with $p |f_{c}^{n}(w)|^{p - 1}$, and use the recurrence

$$
\begin{align}
|\widetilde{\partial}_{c} f_{c}^{n + 1}(w)| = p |f_{c}^{n}(w)|^{p - 1} |\widetilde{\partial}_{c} f_{c}^{n}(w)| + 1
\end{align}
$$

Here $\widetilde{\partial}_{c} f_{c}^{n}(w)$ is “just some real number” that we get by carrying over the quantity that corresponds to $\partial_{c} f_{c}^{n}(w)$ of the Mandelbrot set, symbol and all; it is not the derivative of anything in the Mandelbulb. This derivation is only an analogy with the complex and quaternion cases, and all we know is that it works well in practice[^christensen2011].

```glsl
vec3 tPow(vec3 t, uint n) {
    float r = length(t);
    float a = rATan(t.z, length(t.xy));
    float b = rATan(t.y, t.x);

    r = rPow(r, float(n));
    a = a * float(n);
    b = b * float(n);

    float x = r * cos(a) * cos(b);
    float y = r * cos(a) * sin(b);
    float z = r * sin(a);

    return vec3(x, y, z);
}

// Reference: Inigo Quilez, https://www.shadertoy.com/view/ltfSWn, 2013
// Reference: Vinicius da Silva et al., "Real-Time Rendering of Complex Fractals", 2021
float sdfMandelbulb(Fractal fractal, vec3 w, vec3 c) {
    float dw = 0.0f;
    float dc = 1.0f;

    uint p = fractal.power;

    for (uint i = 0u; i < fractal.maxNumIterations; ++i) {
        float wp = rPow(length(w), float(p - 1u));

        w = tPow(w, p) + c;
        dw = wp * dw * float(p) + dc;

        if (length(w) > fractal.escapeCriterion)
            break;
    }

    float r = length(w);

    return rDiv(r == 0.0f ? r : r * log(r), dw * 2.0f);
}
```

<div class="gallery">
<figure class="align-center">
<img src="images/mandelbulb/power_04.png" alt="The Mandelbulb of power 4" width="3840" height="2160" />
<figcaption>

$p = 4$

</figcaption>
</figure>
<figure class="align-center">
<img src="images/mandelbulb/power_05.png" alt="The Mandelbulb of power 5" width="3840" height="2160" />
<figcaption>

$p = 5$

</figcaption>
</figure>
<figure class="align-center">
<img src="images/mandelbulb/power_06.png" alt="The Mandelbulb of power 6" width="3840" height="2160" />
<figcaption>

$p = 6$

</figcaption>
</figure>
<figure class="align-center">
<img src="images/mandelbulb/power_07.png" alt="The Mandelbulb of power 7" width="3840" height="2160" />
<figcaption>

$p = 7$

</figcaption>
</figure>
<figure class="align-center">
<img src="images/mandelbulb/power_08.png" alt="The Mandelbulb of power 8" width="3840" height="2160" />
<figcaption>

$p = 8$

</figcaption>
</figure>
<figure class="align-center">
<img src="images/mandelbulb/power_09.png" alt="The Mandelbulb of power 9" width="3840" height="2160" />
<figcaption>

$p = 9$

</figcaption>
</figure>
</div>

## Automatic Differentiation

What the normal needs is not the formal derivative but the “true” Jacobian matrix $D_{w} f_{c}^{n}(w)$. Here we compute it by forward-mode automatic differentiation, which updates a pair of a value and its derivative along with the iteration. The update rule comes out just by replacing $w$ with $w + \delta \epsilon$, where $\epsilon$ satisfies $\epsilon^{2} = 0$ (dual numbers).

$$
\begin{align}
f_{c}(w + \delta \epsilon) = w^{2} + c + (w \delta + \delta w) \epsilon
\end{align}
$$

The coefficient of $\epsilon$ is the Jacobian matrix multiplied by $\delta$. If we ignore the order of the product here and write it as $2 w \delta$, we get the formal derivative from the Quaternion Julia Set section.

It is easy to make a dual-number version of a function $f$: take a tuple $(g(x), g'(x))$ that represents a dual number, and return $(f(g(x)), f'(g(x)) g'(x))$. This is just the chain rule, but dual numbers are a handy abstraction that gives us these rules. Whether the numbers are real numbers, complex numbers, or quaternions, once we define the operations of their dual numbers, the derivative of any function written with those operations comes for free. With quaternions in particular, the derivative $w \delta + \delta w$, which keeps the order of the product, comes straight out of the definition. Below is part of the dual number implementation I actually used.

```glsl
// ---------------- dual real ---------------- //

struct DualReal {
    float r;
    float d;
};

DualReal rAdd(DualReal dr1, DualReal dr2) { return DualReal(dr1.r + dr2.r, dr1.d + dr2.d); }

DualReal rMul(DualReal dr1, DualReal dr2) { return DualReal(dr1.r * dr2.r, dr1.d * dr2.r + dr1.r * dr2.d); }

DualReal rPow(DualReal dr, float n) {
    float p = n < 1.0f ? 1.0f / max(rPow(dr.r, 1.0f - n), epsilon) : rPow(dr.r, n - 1.0f);
    return DualReal(rPow(dr.r, n), dr.d * n * p);
}

DualReal rCos(DualReal dr) { return DualReal(cos(dr.r), dr.d * -sin(dr.r)); }
DualReal rSin(DualReal dr) { return DualReal(sin(dr.r), dr.d * cos(dr.r)); }
DualReal rATan(DualReal dr1, DualReal dr2) {
    return DualReal(rATan(dr1.r, dr2.r), rDiv(dr1.d * dr2.r - dr1.r * dr2.d, dr1.r * dr1.r + dr2.r * dr2.r));
}

// ---------------- dual trinion ---------------- //

struct DualTrinion {
    vec3 r;
    vec3 d;
};

DualTrinion tAdd(DualTrinion dt1, DualTrinion dt2) { return DualTrinion(dt1.r + dt2.r, dt1.d + dt2.d); }

DualReal tDot(DualTrinion dt1, DualTrinion dt2) {
    return DualReal(dot(dt1.r, dt2.r), dot(dt1.d, dt2.r) + dot(dt1.r, dt2.d));
}
DualReal tLength(DualTrinion dt) { return rSqrt(tDot(dt, dt)); }

DualTrinion tPow(DualTrinion dt, uint n) {
    DualReal dx = DualReal(dt.r.x, dt.d.x);
    DualReal dy = DualReal(dt.r.y, dt.d.y);
    DualReal dz = DualReal(dt.r.z, dt.d.z);

    DualReal dr = tLength(dt);
    DualReal da = rATan(dz, cLength(DualComplex(dt.r.xy, dt.d.xy)));
    DualReal db = rATan(dy, dx);

    dr = rPow(dr, float(n));
    da = rMul(da, DualReal(float(n), 0.0f));
    db = rMul(db, DualReal(float(n), 0.0f));

    dx = rMul(rMul(dr, rCos(da)), rCos(db));
    dy = rMul(rMul(dr, rCos(da)), rSin(db));
    dz = rMul(dr, rSin(da));

    return DualTrinion(vec3(dx.r, dy.r, dz.r), vec3(dx.d, dy.d, dz.d));
}

// ---------------- dual quaternion ---------------- //

struct DualQuaternion {
    vec4 r;
    vec4 d;
};

DualQuaternion qAdd(DualQuaternion dq1, DualQuaternion dq2) { return DualQuaternion(dq1.r + dq2.r, dq1.d + dq2.d); }

DualQuaternion qMul(DualQuaternion dq1, DualQuaternion dq2) {
    return DualQuaternion(qMul(dq1.r, dq2.r), qMul(dq1.d, dq2.r) + qMul(dq1.r, dq2.d));
}

DualQuaternion qPow(DualQuaternion dq, uint n) {
    DualQuaternion dp = DualQuaternion(vec4(1.0f, vec3(0.0f)), vec4(0.0f, vec3(0.0f)));
    for (uint i = 0u; i < n; ++i) {
        dp = qMul(dp, dq);
    }
    return dp;
}
```

## Surface Normal

The last piece is the normal. The potential $G$ is an implicit representation of the Julia set and the Mandelbrot set, so just as with an SDF, its gradient is the normal. From

$$
\begin{align}
G(w) \approx \widetilde{G}_{n}(w) = \frac{1}{2^{n}} \log |f_{c}^{n}(w)|
\end{align}
$$

we get

$$
\begin{align}
\nabla G(w) \approx \nabla \widetilde{G}_{n}(w) 
& = \frac{1}{2^{n} |f_{c}^{n}(w)|} \nabla \sqrt{f_{c}^{n}(w)^{\top} f_{c}^{n}(w)} \notag \\
& =
\begin{cases}
\dfrac{(D_{w} f_{c}^{n}(w))^{\top} f_{c}^{n}(w)}{2^{n} |f_{c}^{n}(w)|^{2}} & (\text{Julia}) \\
\dfrac{(D_{c} f_{c}^{n}(w))^{\top} f_{c}^{n}(w)}{2^{n} |f_{c}^{n}(w)|^{2}} & (\text{Mandelbrot})
\end{cases}
\end{align}
$$

and so we can finally compute the normal. All that is left is to shade with it.

```glsl
vec3 computeNormalJulia(Fractal fractal, vec4 w, vec4 c) {
    DualQuaternion dwx = DualQuaternion(w, vec4(1.0f, 0.0f, 0.0f, 0.0f));
    DualQuaternion dwy = DualQuaternion(w, vec4(0.0f, 1.0f, 0.0f, 0.0f));
    DualQuaternion dwz = DualQuaternion(w, vec4(0.0f, 0.0f, 1.0f, 0.0f));
    DualQuaternion dww = DualQuaternion(w, vec4(0.0f, 0.0f, 0.0f, 1.0f));

    DualQuaternion dcx = DualQuaternion(c, vec4(0.0f, 0.0f, 0.0f, 0.0f));
    DualQuaternion dcy = DualQuaternion(c, vec4(0.0f, 0.0f, 0.0f, 0.0f));
    DualQuaternion dcz = DualQuaternion(c, vec4(0.0f, 0.0f, 0.0f, 0.0f));
    DualQuaternion dcw = DualQuaternion(c, vec4(0.0f, 0.0f, 0.0f, 0.0f));

    uint p = fractal.power;

    for (uint i = 0u; i < fractal.maxNumIterations; ++i) {
        dwx = qAdd(qPow(dwx, p), dcx);
        dwy = qAdd(qPow(dwy, p), dcy);
        dwz = qAdd(qPow(dwz, p), dcz);
        dww = qAdd(qPow(dww, p), dcw);

        if (length(dwx.r) > fractal.escapeCriterion)
            break;
    }

    mat4 J = mat4(dwx.d, dwy.d, dwz.d, dww.d);

    return rNormalize((dwx.r * J).xyz);
}

vec3 computeNormalMandelbrot(Fractal fractal, vec4 w, vec4 c) {
    DualQuaternion dwx = DualQuaternion(w, vec4(0.0f, 0.0f, 0.0f, 0.0f));
    DualQuaternion dwy = DualQuaternion(w, vec4(0.0f, 0.0f, 0.0f, 0.0f));
    DualQuaternion dwz = DualQuaternion(w, vec4(0.0f, 0.0f, 0.0f, 0.0f));
    DualQuaternion dww = DualQuaternion(w, vec4(0.0f, 0.0f, 0.0f, 0.0f));

    DualQuaternion dcx = DualQuaternion(c, vec4(1.0f, 0.0f, 0.0f, 0.0f));
    DualQuaternion dcy = DualQuaternion(c, vec4(0.0f, 1.0f, 0.0f, 0.0f));
    DualQuaternion dcz = DualQuaternion(c, vec4(0.0f, 0.0f, 1.0f, 0.0f));
    DualQuaternion dcw = DualQuaternion(c, vec4(0.0f, 0.0f, 0.0f, 1.0f));

    uint p = fractal.power;

    for (uint i = 0u; i < fractal.maxNumIterations; ++i) {
        dwx = qAdd(qPow(dwx, p), dcx);
        dwy = qAdd(qPow(dwy, p), dcy);
        dwz = qAdd(qPow(dwz, p), dcz);
        dww = qAdd(qPow(dww, p), dcw);

        if (length(dwx.r) > fractal.escapeCriterion)
            break;
    }

    mat4 J = mat4(dwx.d, dwy.d, dwz.d, dww.d);

    return rNormalize((dwx.r * J).xyz);
}

vec3 computeNormalMandelbulb(Fractal fractal, vec3 w, vec3 c) {
    DualTrinion dwx = DualTrinion(w, vec3(0.0f, 0.0f, 0.0f));
    DualTrinion dwy = DualTrinion(w, vec3(0.0f, 0.0f, 0.0f));
    DualTrinion dwz = DualTrinion(w, vec3(0.0f, 0.0f, 0.0f));

    DualTrinion dcx = DualTrinion(c, vec3(1.0f, 0.0f, 0.0f));
    DualTrinion dcy = DualTrinion(c, vec3(0.0f, 1.0f, 0.0f));
    DualTrinion dcz = DualTrinion(c, vec3(0.0f, 0.0f, 1.0f));

    uint p = fractal.power;

    for (uint i = 0u; i < fractal.maxNumIterations; ++i) {
        dwx = tAdd(tPow(dwx, p), dcx);
        dwy = tAdd(tPow(dwy, p), dcy);
        dwz = tAdd(tPow(dwz, p), dcz);

        if (length(dwx.r) > fractal.escapeCriterion)
            break;
    }

    mat3 J = mat3(dwx.d, dwy.d, dwz.d);

    return rNormalize(dwx.r * J);
}
```

## Path Tracing and Its Approximation

For this post, I implemented a simple path tracer and an approximation of it for real time. The path tracer uses Lambert + height-correlated Smith GGX[^heitz2014] as the BRDF, and simply does importance sampling with a distribution proportional to the BRDF and the cosine. The real-time approximation replaces Monte Carlo integration with things like the split-sum[^karis2013] pre-integration and occlusion by cone tracing[^wright2015]. This post has already become too long, so, also for my own understanding, I would like to write another post on the real-time approximation: which computation in path tracing is approximated, in what way, and on what grounds. You can switch between the two in the WebGL demos below. In path tracing, the Monte Carlo samples are averaged only while the camera is still.

### Quaternion Julia Set

<div class="viewer" data-dimension="3" data-fractal="julia"></div>

### Quaternion Mandelbrot Set

<div class="viewer" data-dimension="3" data-fractal="mandelbrot"></div>

### Mandelbulb

<div class="viewer" data-dimension="3" data-fractal="mandelbulb"></div>

Thank you for reading to the end.

[^hart1996]: Hart, John C. “Sphere Tracing: A Geometric Method for the Antialiased Ray Tracing of Implicit Surfaces.” _The Visual Computer_, 1996.
[^keinert2014]: Keinert, Benjamin, et al. “Enhanced Sphere Tracing.” _STAG: Smart Tools & Apps for Graphics_, 2014.
[^douady1984]: Douady, Adrien, and John H. Hubbard. “Exploring the Mandelbrot Set. The Orsay Notes.” _Publ. Math. Orsay_, 1984.
[^barnsley1988]: Barnsley, Michael F., et al. _The Science of Fractal Images_. Springer, 1988.
[^dang2002]: Dang, Yumei, Louis H. Kauffman, and Daniel J. Sandin. _Hypercomplex Iterations: Distance Estimation and Higher Dimensional Fractals_. World Scientific, 2002.
[^hart1989]: Hart, John C., Daniel J. Sandin, and Louis H. Kauffman. “Ray Tracing Deterministic 3-D Fractals.” _Proceedings of the 16th Annual Conference on Computer Graphics and Interactive Techniques_, 1989.
[^silva2021]: da Silva, Vinícius, et al. “Real-Time Rendering of Complex Fractals.” _Ray Tracing Gems II: Next Generation Real-Time Rendering with DXR, Vulkan, and OptiX_, 2021.
[^white2009]: [White, Daniel. “Mandelbulb: The Unravelling of the Real 3D Mandelbrot Fractal.” _Skytopia_, 2009.](https://www.skytopia.com/project/fractal/mandelbulb.html)
[^quilez2013]: [Quilez, Inigo. “Mandelbulb - Derivative.” _Shadertoy_, 2013.](https://www.shadertoy.com/view/ltfSWn)
[^christensen2011]: [Christensen, Mikael Hvidtfeldt. “Distance Estimated 3D Fractals (V): The Mandelbulb & Different DE Approximations.” _Syntopia_, 2011.](https://blog.hvidtfeldts.net/index.php/2011/09/distance-estimated-3d-fractals-v-the-mandelbulb-different-de-approximations/)
[^heitz2014]: Heitz, Eric. “Understanding the Masking-Shadowing Function in Microfacet-Based BRDFs.” _Journal of Computer Graphics Techniques_, 2014.
[^karis2013]: [Karis, Brian. “Real Shading in Unreal Engine 4.” _SIGGRAPH Course: Physically Based Shading in Theory and Practice_, 2013.](https://blog.selfshadow.com/publications/s2013-shading-course/karis/s2013_pbs_epic_notes_v2.pdf)
[^wright2015]: [Wright, Daniel. “Dynamic Occlusion with Signed Distance Fields.” _SIGGRAPH Course: Advances in Real-Time Rendering in Games_, 2015.](https://advances.realtimerendering.com/s2015/DynamicOcclusionWithSignedDistanceFields.pdf)
