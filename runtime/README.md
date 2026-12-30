# Thread 1 runtime manifest

This is the list for launcher 1.1.0, the Linux x86-64 CUDA 12 server and the public Thread 1 GGUF at [this Hub revision](https://huggingface.co/Aperfold/Thread-1-73B-GGUF/tree/83ba8477503ed9cd8f90a721a5253127cdae122a). The launcher binds to 127.0.0.1 on port 11435, the default upstream for Tavi API.

The GitHub workflow checks the manifest digest and issues a keyless attestation for the **manifest**. It does not build or certify the runtime binary. Download the four files to a clean directory. Use a recent GitHub CLI with access to the public repository. Stop if verification fails.

```bash
hf download Aperfold/Thread-1-73B-GGUF --revision 83ba8477503ed9cd8f90a721a5253127cdae122a --local-dir . RUNTIME.sha256 run-thread.sh llama-server thread-1-73b.gguf
gh attestation verify RUNTIME.sha256 --repo mibuchik/tavi-api --signer-workflow mibuchik/tavi-api/.github/workflows/attest-runtime.yml --source-ref refs/heads/main &&
  echo 'c966cf0a41291a8603a97a3e4adb3101536c6c296d4afafb61f99a48935ea605  RUNTIME.sha256' | sha256sum --check --strict - &&
  sha256sum --check --strict RUNTIME.sha256
```

Inspect the script and review the runtime source and limitations before deciding whether to start the server. See [GitHub's attestation guide](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/use-artifact-attestations) and the [runtime patch](https://huggingface.co/Aperfold/Thread-1-73B-GGUF/tree/ca750737fd9e199aa77fce37703a16835886a07d/runtime).
