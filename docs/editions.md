# Engine and Cluster editions

| Component | Available here | Responsibility |
|---|---|---|
| Praecise Engine | Yes | Runtime APIs, accelerator support, model execution, inference kernels and low-level distribution primitives |
| Praecise Cluster Community | Yes | Operator plans, resident workers, explicit stage routing, quotes, signed results and the gateway protocol |
| Praecise Cluster managed advisor | Separate commercial distribution | Bind an operator policy to an exact plan and model revision, restrict devices and workers, enforce estimated cost and energy ceilings and rank each eligible route |
| Site control plane | Optional integration | Enrolment, identities, machine availability, quotas and admission |

## Run Community

Follow [the build instructions](../praecise-cluster/README.md#build) for the controller and each worker. The existing Cargo package, command names and gateway interface remain available. No commercial license key or private repository is required to build the public source. Run `cargo test --locked -p praecise-cluster` for the CPU-only controller tests. Follow [the gateway guide](site-inference.md) for a quote-only request.

## Operate a managed pool

Use the approved commercial binary, its pinned Engine and worker versions, and the matching operator-supplied policy. Configure the site gateway to start the approved advisor with a plan and `--advisor`. The advisor reads its companion policy on startup. It checks the exact plan digest and constrains eligible workers before quoting. Replacing the binary with Community would remove those extra checks.

Verify the model identity, the gateway scope and the worker receipts independently. A quote does not reserve a slot, guarantee latency or authorize a payment. A fleet console can display an approved estimate without obtaining permission to choose machines.

## Source and release records

The open repository retains its published source and license notices. New commercial changes are developed in a separate private repository. A source revision on the default branch and a versioned release are different records. For repeatable builds, record the exact revision and submodule pins used by the build.
