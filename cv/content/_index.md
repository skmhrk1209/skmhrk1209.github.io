---
title: Hiroki Sakuma
params:
    contact:
        - text: Homepage
          url: https://hirokisakuma.com
        - text: GitHub
          url: https://github.com/skmhrk1209
        - text: LinkedIn
          url: https://www.linkedin.com/in/hiroki-sakuma-9a20a4255
        - text: Google Scholar
          url: https://scholar.google.com/citations?user=pxwY9qIAAAAJ
    sections:
        - title: Education
          entries:
              - school: Institute of Science Tokyo
                location: Tokyo, Japan
                degree: Ph.D. in Systems and Control Engineering
                date: Sep 2025 – Sep 2028 (expected)
                bullets:
                    - "Supervisor: Masatoshi Okutomi"
                    - "Research field: Machine learning, Computer vision, Computer graphics"
                    - Reformulated SDF-based volume rendering as probabilistic surface rendering, where each pixel color is modeled as a mixture distribution induced by the random first ray–surface intersection. Introduced Stochastic Signed Distance Processes (SSDP), which model the SDF along each ray as a stochastic process, inducing a first-passage-time distribution for each ray; published in TMLR 2026.
              - school: Waseda University
                location: Tokyo, Japan
                degree: B.E. in Computer Science and Engineering
                date: Apr 2013 – Mar 2019
                bullets:
                    - "Supervisor: Tetsunori Kobayashi"
                    - "Research field: Computer vision"
        - title: Work
          entries:
              - company: T2 Inc.
                location: Tokyo, Japan
                title: Software Engineer / Tech Lead - Perception
                date: Feb 2024 – Aug 2025
                bullets:
                    - Led the development of robust multi-modal 3D object detectors using cameras, LiDARs, and radars for level-4 autonomous driving trucks as the Tech Lead of the Perception team.
                    - Implemented various multi-modal 3D object detectors from scratch, such as BEVFusion and Cross-Modal Transformer, and demonstrated the effectiveness of utilizing cameras for rainy scenes where LiDAR point clouds are not reliable.
                    - Developed a method to quantify epistemic uncertainty in a single forward pass based on Evidential Deep Learning and incorporated it into the team's object detector, making it possible to automatically detect out-of-distribution scenes during autonomous driving.
                    - Developed a Quantization-Aware Training method that directly optimizes the dynamic range of each layer based on the task loss, enabling INT8 quantization while maintaining accuracy even for high-dynamic-range inputs such as point clouds.
              - company: SenseTime Japan Ltd.
                location: Tokyo, Japan
                title: Researcher / Senior Researcher
                date: May 2019 – Jan 2024
                bullets:
                    - Developed robust perception models for autonomous driving (AD) and advanced driver-assistance systems (ADAS) in collaboration with a major automobile manufacturer.
                    - Developed a stereo depth estimator for robotic lawnmowers by designing an image-to-image style transfer for stereo images and applying it to unsupervised domain adaptation from synthetic to real data, avoiding costly 3D data collection with LiDARs. Published at ICRA 2021.
                    - Developed a gaze estimator for driver monitoring systems (DMS), combining a photometric data augmentation based on Perlin noise for illumination robustness with meta-learning-based semi-supervised learning to exploit a large amount of unlabeled data. Devised a novel pruning method that lets the gaze estimator run on edge devices within 10 milliseconds.
                    - Independently built a PyTorch-based object detection framework from scratch for autonomous driving projects, covering various object detectors and training algorithms such as meta-learning, channel pruning, and quantization-aware training; the framework was used in various projects of the company. Integrated uncertainty quantification into object detection and designed uncertainty-based active learning for an effective annotation pipeline.
                    - Devised a novel weakly supervised 3D object detection method to avoid the prohibitive cost of annotating 3D labels on LiDAR point clouds, decomposing the signed distance field (SDF) of each instance into a cuboid SDF and a novel _residual distance field_ and integrating SDF-based volumetric rendering into auto-labeling. Achieved performance comparable to fully supervised methods; presented at CVPR 2024.
        - title: Publications
          entries:
              - bullets:
                    - "**Hiroki Sakuma**, Masatoshi Okutomi. Stochastic Signed Distance Processes. _Transactions on Machine Learning Research (TMLR)_, 2026."
                    - 'Zihua Liu\*, **Hiroki Sakuma\***, Masatoshi Okutomi. VSRD: Instance-Aware Volumetric Silhouette Rendering for Weakly Supervised 3D Object Detection. _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_, 2024. (\* Equal contribution)'
                    - "**Hiroki Sakuma**, Yoshinori Konishi. Geometry-Aware Unsupervised Domain Adaptation for Stereo Matching. _2021 IEEE International Conference on Robotics and Automation (ICRA)_, 2021."
                    - Yuhki Hatakeyama, **Hiroki Sakuma**, Yoshinori Konishi, Kohei Suenaga. Visualizing Color-wise Saliency of Black-Box Image Classification Models. _Proceedings of the Asian Conference on Computer Vision (ACCV)_, 2020.
        - title: Awards and Honors
          entries:
              - bullets:
                    - Gold Reviewer (International Conference on Machine Learning, 2026)
                    - JST BOOST (Japan Science and Technology Agency, 2025) - Selected as a supported doctoral student of the Program for Development of Co-creative Experts towards Top-level AI Research (Science Tokyo BOOST), Grant Number JPMJBS2430.
                    - Outstanding Award (SenseTime Group Inc., 2022) - Awarded for exceptional contributions to autonomous driving projects.
                    - Excellent Paper Award (Meeting on Image Recognition and Understanding, 2020) - Awarded for the paper on unsupervised domain adaptation for stereo matching.
        - title: Skills
          lines:
              - label: Technical
                text: C/C++, Python, GLSL, PyTorch, TensorFlow
              - label: Languages
                text: Japanese (native), English (intermediate)
---
