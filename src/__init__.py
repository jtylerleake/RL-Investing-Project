import os

# Workaround for a torch._dynamo circular-import issue seen with PyTorch 2.6+.
# Must run before torch is first imported, so it lives in the package init.
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
