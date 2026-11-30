"""Add batch-matched stock DFlash controls to the pinned paper runner."""

from dataclasses import replace

from sglang_engine import exp2_runner as runner


paper_batch_arms = runner.batch_arms


def batch_arms_with_stock(batch_sizes=(1, 2, 4), deltas=(0.0,)):
    original = paper_batch_arms(batch_sizes, deltas)
    stock = runner.table1_arms()["direct_stock_d0"]
    arms = {}
    for name, arm in original.items():
        arms[name] = arm
        if arm.mode == "direct" and arm.delta == 0.0:
            control = replace(
                stock,
                name=f"direct_stock_d0_b{arm.batch_size}",
                batch_size=arm.batch_size,
                max_total_tokens=arm.max_total_tokens,
            )
            arms[control.name] = control
    return arms


if __name__ == "__main__":
    # Only the coordinator enumerates arms. Native workers receive serialized ArmConfig values.
    runner.batch_arms = batch_arms_with_stock
    runner.main()
