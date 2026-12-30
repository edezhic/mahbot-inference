// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use mahbot_inference::graphs::{
    DAC_STAGES, DAC_UPSAMPLE, DAC_UPSAMPLE_STAGE, dac_stage_io, samples_per_frame,
};

#[test]
fn the_forms_are_the_emitters() {
    for (stage, &(k, s, cout)) in DAC_UPSAMPLE.iter().enumerate() {
        let (_, l) = dac_stage_io(DAC_UPSAMPLE_STAGE + stage, 1);
        let (next_cin, next_l) = dac_stage_io(DAC_UPSAMPLE_STAGE + stage + 1, 1);
        assert_eq!(
            s,
            next_l / l,
            "stage {stage}: the stride is the stage's length ratio"
        );
        assert_eq!(k, 2 * s, "stage {stage}: the kernel is twice the stride");
        assert_eq!(
            cout, next_cin,
            "stage {stage}: writes the channels the next stage reads"
        );
    }
    assert_eq!(
        4 * DAC_UPSAMPLE.iter().map(|f| f.1).product::<usize>(),
        samples_per_frame(),
        "the four strides and the two leading 2× must make the samples-per-frame constant"
    );
    assert_eq!(
        dac_stage_io(DAC_STAGES, 1).0,
        1,
        "the final stage writes mono"
    );
}
