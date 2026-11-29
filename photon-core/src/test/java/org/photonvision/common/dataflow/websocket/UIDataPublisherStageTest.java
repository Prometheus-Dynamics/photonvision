package org.photonvision.common.dataflow.websocket;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Map;
import org.junit.jupiter.api.Test;

class UIDataPublisherStageTest {
    @Test
    void stagesAreMillisecondsAfterTheSensorAndAbsentOnesAreLeftOut() {
        long[] stages = new long[10];
        stages[0] = 1_000_000_000L; // sensor start of frame
        stages[1] = 1_002_000_000L; // dequeued: 2 ms
        stages[2] = 0; // no ISP stamp
        stages[3] = 0; // no queue stamp
        stages[4] = 1_005_000_000L; // taken: 5 ms

        Map<String, Object> out = UIDataPublisher.stageMillis(stages);

        assertEquals(2.0, (Double) out.get("dequeued"), 1e-9);
        assertEquals(5.0, (Double) out.get("taken"), 1e-9);
        assertFalse(out.containsKey("ispDone"));
        assertFalse(out.containsKey("queued"));
        assertFalse(out.containsKey("sensor"), "the origin is not a stage of its own");
    }

    @Test
    void noSensorStampMeansNoStages() {
        long[] stages = new long[10];
        stages[1] = 2_000_000L;
        assertTrue(UIDataPublisher.stageMillis(stages).isEmpty());
    }
}
