import { afterEach, expect, it, vi } from "vitest";
import { blendshapes } from "@opendeaf/avatar";
import { requestNeuralSignClip } from "../src/FamilyChat";

afterEach(() => vi.unstubAllGlobals());

it.each([
  { capability: { has_arkit_face: true }, value: 0, observed: true, weight: 0 },
  { capability: { has_arkit_face: false }, value: 0.25, observed: false, weight: 0 },
  { capability: {}, value: 0.25, observed: true, weight: 0.25 },
  { capability: {}, value: 0, observed: false, weight: 0 },
])("propagates neural response face capability to playback ($observed, $weight)", async ({
  capability, value, observed, weight,
}) => {
  const features = new Array<number>(356).fill(0);
  features[294] = value;
  const request = {
    text: "屋企食飯", sign_language: "hksl", written_script: "zh-Hant-HK" as const, nmm_tags: [],
  };
  const signal = new AbortController().signal;
  const fetchMock = vi.fn().mockResolvedValue(Response.json({
    status: "ok", is_high_stakes: false, sign_language: "hksl", written_script: "zh-Hant-HK", fps: 24,
    frames: [features], ...capability,
  }));
  vi.stubGlobal("fetch", fetchMock);

  const result = await requestNeuralSignClip(request, signal);
  expect(fetchMock).toHaveBeenCalledWith("/api/neural-slg", expect.objectContaining({
    method: "POST", body: JSON.stringify(request), signal,
  }));
  expect(result.blocked).toBe(false);
  const frame = result.clip?.frames[0];
  expect(frame?.masks.hasArkitFace).toBe(observed);
  expect(blendshapes(frame!).browDownLeft).toBe(weight);
});
