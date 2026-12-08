FROM ubuntu:24.04 AS build-base
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*

FROM build-base AS cpu
WORKDIR /src
COPY . .
ARG BUILD_JOBS=4
RUN cmake -S . -B /build -G Ninja \
    && cmake --build /build --parallel "$BUILD_JOBS"

FROM build-base AS sycl-toolchain
RUN apt-get update && apt-get install -y --no-install-recommends curl gpg \
    && curl -fsSLo /tmp/oneapi.pub https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
    && curl -fsSLo /tmp/intel-gpu.pub https://repositories.intel.com/gpu/intel-graphics.key \
    && gpg --dearmor -o /usr/share/keyrings/oneapi.gpg /tmp/oneapi.pub \
    && gpg --dearmor -o /usr/share/keyrings/intel-gpu.gpg /tmp/intel-gpu.pub \
    && printf '%s\n' 'deb [signed-by=/usr/share/keyrings/oneapi.gpg] https://apt.repos.intel.com/oneapi all main' > /etc/apt/sources.list.d/oneapi.list \
    && printf '%s\n' 'deb [signed-by=/usr/share/keyrings/intel-gpu.gpg] https://repositories.intel.com/gpu/ubuntu noble unified' > /etc/apt/sources.list.d/intel-gpu.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
       intel-oneapi-compiler-dpcpp-cpp-2026.2=2026.2.1-990 intel-ocloc=25.13.33276.22-1133~24.04 \
    && rm -rf /var/lib/apt/lists/* /tmp/oneapi.pub /tmp/intel-gpu.pub

FROM sycl-toolchain AS sycl
RUN apt-get update && apt-get install -y --no-install-recommends \
    libigc2=2.10.11-1133~24.04 libigdfcl2=2.10.11-1133~24.04 \
    && rm -rf /var/lib/apt/lists/*
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
WORKDIR /src
COPY . .
ARG BUILD_JOBS=4
ARG SYCL_DEVICE=acm-g10
RUN source /opt/intel/oneapi/setvars.sh \
    && CC=icx CXX=icpx cmake -S . -B /build -G Ninja \
       -DQWEN4_ENABLE_SYCL=ON -DQWEN4_SYCL_DEVICE="$SYCL_DEVICE" \
    && cmake --build /build --parallel "$BUILD_JOBS"
