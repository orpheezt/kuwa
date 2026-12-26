def list_inductor_backends() -> None:
    from ._backends import get_compile_backends

    backends = get_compile_backends()

    print("kuwahara-torch backends:")
    print("  eager       - Shared PyTorch pooling")
    print("  direct      - Direct conv2d per quadrant")
    print("  integral    - Summed-area table (float64)")
    print("  separable   - Separable 1D avg_pool2d")
    print("  inductor    - torch.compile(backend=inductor)")

    if "turbine_cpu" in backends:
        print("  turbine_cpu - torch.compile(backend=turbine_cpu)")
    else:
        print("  turbine_cpu - (unavailable in this environment)")
