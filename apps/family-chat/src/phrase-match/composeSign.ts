import {
  normalizeHolisticFrames,
  type CanonicalPoseClip,
  type Landmark3D,
  type RawHolisticFrame,
} from "@opendeaf/pose";
import { normalizePhraseLabel, type PhraseEntry } from "./bank.js";

export type NmmTag = "[BROW_UP_YN_Q]" | "[BROW_FURROW_WH_Q]" | "[HEADSHAKE_NEG]";

export type IllustratedConcept =
  | "WAVE"
  | "BYE"
  | "EAT"
  | "WATER"
  | "HOME"
  | "WE"
  | "I"
  | "YOU"
  | "FAMILY"
  | "DAD"
  | "MOM"
  | "GO"
  | "COME"
  | "WAIT"
  | "MEET"
  | "DOWNSTAIRS"
  | "UPSTAIRS"
  | "CALL"
  | "SEE"
  | "SAY"
  | "AGAIN"
  | "HELP"
  | "BUY"
  | "COOK"
  | "SLEEP"
  | "WORK"
  | "SCHOOL"
  | "TODAY"
  | "TONIGHT"
  | "TOMORROW"
  | "YESTERDAY"
  | "TIME"
  | "THANKS"
  | "SORRY"
  | "PLEASE"
  | "LOVE"
  | "GOOD"
  | "HAPPY"
  | "TIRED"
  | "HUNGRY"
  | "YES"
  | "NO"
  | "QUESTION"
  | "NUM_0"
  | "NUM_1"
  | "NUM_2"
  | "NUM_3"
  | "NUM_4"
  | "NUM_5"
  | "NUM_6"
  | "NUM_7"
  | "NUM_8"
  | "NUM_9"
  | "NUM_10";

const FILLER_TOKENS = new Set([
  "a",
  "an",
  "the",
  "at",
  "in",
  "on",
  "of",
  "to",
  "for",
  "with",
  "by",
  "from",
  "into",
  "is",
  "are",
  "am",
  "was",
  "were",
  "be",
  "been",
  "being",
  "do",
  "does",
  "did",
  "will",
  "would",
  "shall",
  "should",
  "can",
  "could",
  "may",
  "might",
  "have",
  "has",
  "had",
  "that",
  "this",
  "these",
  "those",
  "and",
  "or",
  "so",
  "then",
  "just",
  "very",
  "really",
  "let",
  "lets",
  "let's",
  "嘅",
  "的",
  "咗",
  "了",
  "喺",
  "在",
  "着",
  "著",
  "得",
  "地",
  "呀",
  "啊",
  "呢",
  "啦",
  "嘛",
  "嗎",
  "吗",
  "吧",
  "喔",
  "哦",
]);

const CONCEPT_ALIASES: Record<IllustratedConcept, readonly string[]> = {
  WAVE: ["wave", "hello", "hi", "hey", "你好", "哈囉", "哈喽", "早晨", "早安"],
  BYE: ["bye", "goodbye", "seeyou", "拜拜", "再見", "再见", "遲啲見", "回头见"],
  EAT: [
    "eat",
    "eating",
    "ate",
    "eaten",
    "food",
    "meal",
    "dinner",
    "lunch",
    "breakfast",
    "supper",
    "snack",
    "rice",
    "noodle",
    "noodles",
    "dimsum",
    "食",
    "吃",
    "食飯",
    "吃饭",
    "晚飯",
    "晚饭",
    "晚餐",
    "午飯",
    "午饭",
    "午餐",
    "早餐",
    "早飯",
    "飯",
    "饭",
    "嘢食",
    "食物",
  ],
  WATER: [
    "water",
    "drink",
    "drinking",
    "drank",
    "tea",
    "coffee",
    "soup",
    "juice",
    "milk",
    "飲",
    "喝",
    "飲水",
    "喝水",
    "飲茶",
    "喝茶",
    "水",
    "茶",
    "湯",
    "汤",
    "咖啡",
  ],
  HOME: [
    "home",
    "house",
    "apartment",
    "flat",
    "room",
    "indoor",
    "inside",
    "屋企",
    "家",
    "返屋企",
    "回家",
    "在家",
    "喺屋企",
    "家裡",
    "家里",
    "屋",
  ],
  WE: ["we", "us", "our", "ours", "ourselves", "我哋", "我們", "我们", "咱們", "咱们"],
  I: ["i", "me", "my", "mine", "myself", "我"],
  YOU: ["you", "your", "yours", "yourself", "你", "您", "你哋", "你們", "你们"],
  FAMILY: ["family", "parents", "relatives", "屋企人", "家人", "一家人", "家庭"],
  DAD: ["dad", "daddy", "father", "papa", "爸爸", "老竇", "老豆", "阿爸", "爸", "父親", "父亲"],
  MOM: ["mom", "mum", "mommy", "mother", "mama", "媽媽", "妈妈", "阿媽", "媽", "妈", "母親", "母亲"],
  GO: ["go", "going", "went", "gone", "walk", "leave", "leaving", "head", "去", "行", "走", "出門", "出门", "離開", "离开"],
  COME: ["come", "coming", "came", "arrive", "arriving", "arrived", "here", "back", "return", "嚟", "來", "来", "返嚟", "回來", "回来", "到"],
  WAIT: ["wait", "waiting", "stop", "hold", "stay", "moment", "minute", "等", "等陣", "等等", "等一陣", "等一下", "停", "留"],
  MEET: ["meet", "meeting", "met", "together", "pickup", "pick", "join", "見面", "见面", "見", "见", "接", "一齊", "一起", "搵", "找"],
  DOWNSTAIRS: ["downstairs", "down", "below", "lobby", "ground", "落樓", "下樓", "下楼", "樓下", "楼下", "落去", "下去"],
  UPSTAIRS: ["upstairs", "up", "above", "上樓", "上楼", "樓上", "楼上", "上去"],
  CALL: ["call", "calling", "called", "phone", "ring", "video", "facetime", "打電話", "打电话", "電話", "电话", "致電", "視像", "视频"],
  SEE: ["see", "seeing", "saw", "look", "watch", "watching", "read", "睇", "看", "睇見", "看見", "看见", "望"],
  SAY: ["say", "saying", "said", "tell", "telling", "told", "talk", "speak", "chat", "ask", "講", "說", "说", "話", "话", "傾計", "聊天", "問", "问"],
  AGAIN: ["again", "repeat", "more", "another", "once", "講多次", "再說一次", "再说一次", "再", "多一次", "重複", "重复"],
  HELP: ["help", "helping", "assist", "support", "幫", "帮", "幫手", "幫忙", "帮忙", "幫助", "帮助"],
  BUY: ["buy", "buying", "bought", "shop", "shopping", "market", "store", "groceries", "買", "买", "買嘢", "买东西", "超市", "街市"],
  COOK: ["cook", "cooking", "cooked", "make", "prepare", "kitchen", "煮", "煮飯", "做飯", "做饭", "炒", "廚房", "厨房"],
  SLEEP: ["sleep", "sleeping", "slept", "rest", "resting", "bed", "nap", "goodnight", "瞓", "瞓覺", "睡", "睡覺", "睡觉", "休息", "早唞", "晚安"],
  WORK: ["work", "working", "worked", "office", "job", "busy", "meeting", "返工", "工作", "上班", "做嘢", "忙", "公司"],
  SCHOOL: ["school", "study", "studying", "class", "learn", "homework", "返學", "上學", "上学", "學校", "学校", "讀書", "读书", "學習", "学习"],
  TODAY: ["today", "now", "rightnow", "currently", "今日", "今天", "而家", "現在", "现在"],
  TONIGHT: ["tonight", "night", "evening", "pm", "今晚", "晚上", "夜晚", "今晩"],
  TOMORROW: ["tomorrow", "next", "聽日", "明天", "明日"],
  YESTERDAY: ["yesterday", "last", "尋日", "昨天", "昨日"],
  TIME: ["time", "clock", "oclock", "hour", "when", "late", "early", "soon", "時間", "时间", "幾點", "几点", "點", "点", "鐘", "钟", "遲", "早", "快"],
  THANKS: ["thank", "thanks", "thankyou", "appreciate", "grateful", "唔該", "唔该", "多謝", "多谢", "謝謝", "谢谢", "感謝", "感谢"],
  SORRY: ["sorry", "apologize", "excuse", "pardon", "對唔住", "對不起", "对不起", "唔好意思", "抱歉"],
  PLEASE: ["please", "pls", "kindly", "請", "请", "麻煩", "麻烦"],
  LOVE: ["love", "miss", "care", "hug", "dear", "愛", "爱", "錫", "掛住", "想你", "想念"],
  GOOD: ["good", "ok", "okay", "fine", "great", "nice", "well", "sure", "ready", "safe", "done", "好", "好呀", "好啊", "掂", "可以", "沒問題", "没问题", "冇問題", "安全", "完成"],
  HAPPY: ["happy", "glad", "joy", "excited", "fun", "smile", "開心", "开心", "高興", "高兴", "快樂", "快乐"],
  TIRED: ["tired", "sleepy", "exhausted", "weak", "攰", "累", "疲倦", "眼瞓", "困"],
  HUNGRY: ["hungry", "starving", "full", "肚餓", "餓", "饿", "肚饿"],
  YES: ["yes", "yeah", "yep", "right", "correct", "agree", "係", "是", "對", "对", "啱", "同意"],
  NO: ["no", "not", "don't", "dont", "doesn't", "didn't", "won't", "can't", "cannot", "never", "none", "nope", "唔", "唔係", "不是", "不", "冇", "沒", "没", "未", "不要", "唔好", "別", "别"],
  QUESTION: ["what", "where", "who", "why", "how", "which", "咩", "乜", "乜嘢", "邊度", "哪裡", "哪里", "邊個", "誰", "谁", "點解", "為什麼", "为什么", "點樣", "怎麼", "怎么", "幾時", "什么时候"],
  NUM_0: ["0", "zero", "零", "〇"],
  NUM_1: ["1", "one", "一"],
  NUM_2: ["2", "two", "二", "兩", "两"],
  NUM_3: ["3", "three", "三"],
  NUM_4: ["4", "four", "四"],
  NUM_5: ["5", "five", "五"],
  NUM_6: ["6", "six", "六"],
  NUM_7: ["7", "seven", "七"],
  NUM_8: ["8", "eight", "八"],
  NUM_9: ["9", "nine", "九"],
  NUM_10: ["10", "ten", "十"],
};

const ALIAS_TO_CONCEPT = new Map<string, IllustratedConcept>();
for (const [concept, aliases] of Object.entries(CONCEPT_ALIASES) as [
  IllustratedConcept,
  readonly string[],
][]) {
  ALIAS_TO_CONCEPT.set(concept.toLowerCase(), concept);
  for (const alias of aliases) {
    ALIAS_TO_CONCEPT.set(normalizePhraseLabel(alias), concept);
  }
}

// Multi-character CJK phrases ordered longest-first for greedy tokenization of CJK strings
const CJK_COMPOUNDS = [...ALIAS_TO_CONCEPT.keys()]
  .filter((k) => /[\u3400-\u9fff]{2,}/.test(k))
  .sort((a, b) => b.length - a.length);

const point = (x: number, y: number, z = 0): Landmark3D => ({
  x,
  y,
  z,
  confidence: 1,
});

function buildHand(
  wrist: Landmark3D,
  curls: readonly number[],
  tilt: number,
  left = false,
): Landmark3D[] {
  const out = [wrist];
  for (let finger = 0; finger < 5; finger++) {
    const thumb = finger === 0;
    const baseX = thumb ? -0.105 : (finger - 2.5) * 0.057;
    const baseY = thumb ? 0.06 : 0.21 - Math.abs(finger - 2) * 0.018;
    let x = baseX,
      y = baseY,
      z = 0;
    for (let j = 0; j < 4; j++) {
      if (j > 0) {
        const angle = curls[finger] * (0.65 + j * 0.55);
        x += thumb ? -0.037 * Math.cos(angle) : (finger - 2.5) * 0.005;
        y += (thumb ? 0.032 : 0.06) * Math.cos(angle);
        z += 0.055 * Math.sin(angle);
      }
      const dx = (left ? -1 : 1) * x;
      out.push(
        point(
          wrist.x + dx * Math.cos(tilt) - y * Math.sin(tilt),
          wrist.y + dx * Math.sin(tilt) + y * Math.cos(tilt),
          wrist.z + z,
        ),
      );
    }
  }
  return out;
}

const CURL_OPEN = [0.05, 0.05, 0.05, 0.05, 0.05] as const;
const CURL_RELAX = [0.22, 0.28, 0.3, 0.32, 0.35] as const;
const CURL_POINT = [1.05, 0.02, 1.25, 1.25, 1.25] as const;
const CURL_V = [1.05, 0.02, 0.02, 1.25, 1.25] as const;
const CURL_FIST = [1.05, 1.3, 1.3, 1.3, 1.3] as const;
const CURL_THUMBS_UP = [0.02, 1.3, 1.3, 1.3, 1.3] as const;
const CURL_PHONE = [0.02, 1.28, 1.28, 1.28, 0.02] as const;
const CURL_CUP = [0.18, 0.62, 0.64, 0.68, 0.7] as const;
const CURL_BUNCH = [0.8, 0.85, 0.87, 0.9, 0.92] as const;

function numberCurls(n: number): readonly number[] {
  switch (n) {
    case 0:
      return CURL_BUNCH;
    case 1:
      return [1.05, 0.02, 1.25, 1.25, 1.25];
    case 2:
      return [1.05, 0.02, 0.02, 1.25, 1.25];
    case 3:
      return [0.02, 0.02, 0.02, 1.25, 1.25];
    case 4:
      return [1.05, 0.02, 0.02, 0.02, 0.02];
    case 5:
      return CURL_OPEN;
    case 6:
      return [0.85, 0.02, 0.02, 0.02, 1.1];
    case 7:
      return [0.85, 0.02, 0.02, 1.1, 0.02];
    case 8:
      return [0.85, 0.02, 1.1, 0.02, 0.02];
    case 9:
      return [0.85, 1.1, 0.02, 0.02, 0.02];
    default:
      return CURL_THUMBS_UP;
  }
}

export function synthesizeConceptFrames(
  concept: IllustratedConcept,
  nmmTags: readonly NmmTag[] = [],
  count = 26,
): RawHolisticFrame[] {
  const hasNeg = nmmTags.includes("[HEADSHAKE_NEG]");
  const hasWh = nmmTags.includes("[BROW_FURROW_WH_Q]");
  const hasYn = !hasWh && nmmTags.includes("[BROW_UP_YN_Q]");

  return Array.from({ length: count }, (_, i) => {
    const t = i / Math.max(count - 1, 1);
    const wave = Math.sin(t * 4 * Math.PI);
    const waveSlow = Math.sin(t * 2 * Math.PI);
    const pulse = (1 - Math.cos(t * 2 * Math.PI)) / 2;
    const doublePulse = (1 - Math.cos(t * 4 * Math.PI)) / 2;

    let rw = point(0.6, -0.38, 0.26);
    let lw = point(-0.58, -0.5, 0.2);
    let rCurl: readonly number[] = CURL_RELAX;
    let lCurl: readonly number[] = CURL_RELAX;
    let rTilt = 0;
    let lTilt = -0.18;
    let yaw = 0;
    let pitch = 0;
    const shapes = new Array<number>(52).fill(0);

    switch (concept) {
      case "WAVE":
        rw = point(0.78 + 0.15 * wave, 0.44, 0.28);
        rTilt = 0.42 * wave;
        rCurl = CURL_OPEN;
        shapes[43] = shapes[44] = 0.55;
        break;
      case "BYE":
        rw = point(0.72 + 0.1 * wave, 0.32, 0.3);
        rTilt = 0.3 * wave;
        rCurl = CURL_OPEN;
        shapes[43] = shapes[44] = 0.4;
        break;
      case "EAT":
        rw = point(0.18 - 0.1 * doublePulse, -0.16 + 0.46 * doublePulse, 0.38);
        rTilt = 0.85;
        rCurl = CURL_BUNCH;
        shapes[24] = 0.35 * doublePulse;
        break;
      case "WATER":
        rw = point(0.3 - 0.14 * pulse, 0.02 + 0.34 * pulse, 0.36);
        rTilt = 0.2 + 0.65 * pulse;
        rCurl = CURL_CUP;
        shapes[37] = 0.65 * pulse;
        break;
      case "HOME":
        // Two flat hands form a pitched roof (/\) in front of upper chest, then glide slightly out for walls
        rw = point(0.12 + 0.22 * t, 0.26 - 0.18 * t, 0.38);
        lw = point(-0.12 - 0.22 * t, 0.26 - 0.18 * t, 0.38);
        rCurl = CURL_OPEN;
        lCurl = CURL_OPEN;
        rTilt = 0.72 * (1 - 0.85 * t);
        lTilt = -0.72 * (1 - 0.85 * t);
        break;
      case "WE":
        // Right index arcs smoothly across chest from left shoulder to right shoulder
        rw = point(-0.24 + 0.52 * t, 0.02 + 0.08 * pulse, 0.34 + 0.06 * pulse);
        rCurl = CURL_POINT;
        rTilt = 0.9 - 1.5 * t;
        break;
      case "I":
        rw = point(0.18 - 0.16 * pulse, -0.02 + 0.06 * pulse, 0.32 - 0.08 * pulse);
        rCurl = CURL_POINT;
        rTilt = 1.25;
        break;
      case "YOU":
        rw = point(0.14, 0.08, 0.36 + 0.26 * pulse);
        rCurl = CURL_POINT;
        rTilt = 0.2;
        break;
      case "FAMILY":
        // Both curved hands trace a warm circle meeting in front of chest
        rw = point(0.08 + 0.26 * Math.sin(t * Math.PI), 0.04, 0.36 + 0.14 * (1 - Math.cos(t * Math.PI)));
        lw = point(-0.08 - 0.26 * Math.sin(t * Math.PI), 0.04, 0.36 + 0.14 * (1 - Math.cos(t * Math.PI)));
        rCurl = CURL_CUP;
        lCurl = CURL_CUP;
        rTilt = 0.5;
        lTilt = -0.5;
        shapes[43] = shapes[44] = 0.45;
        break;
      case "DAD":
        rw = point(0.16, 0.48 + 0.05 * doublePulse, 0.34 - 0.06 * doublePulse);
        rCurl = CURL_OPEN;
        rTilt = 0.35;
        break;
      case "MOM":
        rw = point(0.16, 0.24 + 0.04 * doublePulse, 0.34 - 0.06 * doublePulse);
        rCurl = CURL_OPEN;
        rTilt = 0.35;
        break;
      case "GO":
        rw = point(0.28, -0.06 + 0.14 * t, 0.32 + 0.3 * t);
        lw = point(-0.28, -0.1 + 0.14 * t, 0.3 + 0.26 * t);
        rCurl = CURL_POINT;
        lCurl = CURL_POINT;
        rTilt = -0.35;
        lTilt = 0.35;
        break;
      case "COME":
        rw = point(0.32 - 0.16 * pulse, 0.04, 0.56 - 0.24 * pulse);
        lw = point(-0.32 + 0.16 * pulse, 0.04, 0.56 - 0.24 * pulse);
        rCurl = CURL_POINT;
        lCurl = CURL_POINT;
        rTilt = 0.65;
        lTilt = -0.65;
        break;
      case "WAIT":
        rw = point(0.32, 0.08 + 0.04 * pulse, 0.48);
        lw = point(-0.32, 0.08 + 0.04 * pulse, 0.48);
        rCurl = CURL_OPEN;
        lCurl = CURL_OPEN;
        rTilt = -0.08;
        lTilt = 0.08;
        break;
      case "MEET":
        rw = point(0.42 - 0.34 * pulse, 0.02, 0.4);
        lw = point(-0.42 + 0.34 * pulse, 0.02, 0.4);
        rCurl = CURL_POINT;
        lCurl = CURL_POINT;
        rTilt = 0.1;
        lTilt = -0.1;
        break;
      case "DOWNSTAIRS":
        rw = point(0.32, -0.08 - 0.52 * t, 0.34);
        lw = point(-0.44 + 0.3 * t, -0.36, 0.36);
        rTilt = 2.85;
        rCurl = CURL_POINT;
        break;
      case "UPSTAIRS":
        rw = point(0.32, -0.46 + 0.62 * t, 0.34);
        rTilt = 0.1;
        rCurl = CURL_POINT;
        break;
      case "CALL":
        rw = point(0.36 - 0.06 * pulse, 0.34 + 0.05 * pulse, 0.24);
        rCurl = CURL_PHONE;
        rTilt = 0.55;
        break;
      case "SEE":
        rw = point(0.18, 0.34, 0.34 + 0.24 * pulse);
        rCurl = CURL_V;
        rTilt = 0.15;
        break;
      case "SAY":
        rw = point(0.12, 0.28, 0.34 + 0.24 * pulse);
        rCurl = CURL_POINT;
        rTilt = 0.9;
        shapes[24] = 0.25 * pulse;
        break;
      case "AGAIN":
        rw = point(0.34 - 0.48 * pulse, -0.18 - 0.08 * pulse, 0.4);
        lw = point(-0.2, -0.36, 0.4);
        rTilt = 1.1;
        rCurl = CURL_RELAX;
        lCurl = CURL_OPEN;
        shapes[2] = 0.5;
        break;
      case "HELP":
        rw = point(0.08, -0.24 + 0.28 * pulse, 0.4);
        lw = point(-0.08, -0.32 + 0.28 * pulse, 0.4);
        rCurl = CURL_THUMBS_UP;
        lCurl = CURL_OPEN;
        lTilt = -1.2;
        break;
      case "BUY":
        rw = point(0.08 + 0.16 * t, -0.24 + 0.28 * pulse, 0.38 + 0.18 * t);
        lw = point(-0.12, -0.32, 0.38);
        rCurl = CURL_BUNCH;
        lCurl = CURL_OPEN;
        lTilt = -1.2;
        break;
      case "COOK":
        rw = point(0.06, -0.2 + 0.08 * doublePulse, 0.4);
        lw = point(-0.1, -0.28, 0.4);
        rCurl = CURL_OPEN;
        lCurl = CURL_OPEN;
        rTilt = 1.1 * Math.cos(t * 2 * Math.PI);
        lTilt = -1.2;
        break;
      case "SLEEP":
        rw = point(0.28, 0.32, 0.26);
        lw = point(0.2, 0.26, 0.3);
        rCurl = CURL_OPEN;
        lCurl = CURL_OPEN;
        rTilt = 0.45;
        lTilt = 0.35;
        pitch = 0.18 * pulse;
        shapes[8] = shapes[9] = 0.85 * pulse;
        break;
      case "WORK":
        rw = point(0.1, -0.16 + 0.14 * doublePulse, 0.4);
        lw = point(-0.12, -0.28, 0.4);
        rCurl = CURL_FIST;
        lCurl = CURL_FIST;
        rTilt = 0.6;
        lTilt = -0.6;
        break;
      case "SCHOOL":
        rw = point(0.26 - 0.2 * doublePulse, -0.1, 0.4);
        lw = point(-0.26 + 0.2 * doublePulse, -0.1, 0.4);
        rCurl = CURL_OPEN;
        lCurl = CURL_OPEN;
        rTilt = 0.4;
        lTilt = -0.4;
        break;
      case "TODAY":
        rw = point(0.32, -0.12 - 0.16 * doublePulse, 0.4);
        lw = point(-0.32, -0.12 - 0.16 * doublePulse, 0.4);
        rCurl = CURL_OPEN;
        lCurl = CURL_OPEN;
        rTilt = 1.2;
        lTilt = -1.2;
        break;
      case "TONIGHT":
        rw = point(0.26 - 0.24 * t, 0.06 - 0.22 * t, 0.42);
        lw = point(-0.14, -0.26, 0.4);
        rCurl = CURL_OPEN;
        lCurl = CURL_OPEN;
        rTilt = 1.25;
        lTilt = -1.25;
        break;
      case "TOMORROW":
        rw = point(0.24, 0.26, 0.3 + 0.28 * t);
        rCurl = CURL_THUMBS_UP;
        rTilt = -0.35 * t;
        break;
      case "YESTERDAY":
        rw = point(0.26, 0.26 + 0.08 * t, 0.34 - 0.24 * t);
        rCurl = CURL_THUMBS_UP;
        rTilt = 0.35 * t;
        break;
      case "TIME":
        rw = point(-0.08, -0.22 + 0.12 * doublePulse, 0.4);
        lw = point(-0.16, -0.3, 0.4);
        rCurl = CURL_POINT;
        lCurl = CURL_FIST;
        rTilt = 1.4;
        break;
      case "THANKS":
        rw = point(0.1, 0.28 - 0.14 * t, 0.32 + 0.26 * t);
        rCurl = CURL_OPEN;
        rTilt = 0.9;
        shapes[43] = shapes[44] = 0.65;
        pitch = 0.12 * pulse;
        break;
      case "SORRY":
        rw = point(0.06 + 0.1 * Math.cos(t * 2 * Math.PI), -0.02 + 0.1 * Math.sin(t * 2 * Math.PI), 0.34);
        rCurl = CURL_FIST;
        shapes[2] = 0.45;
        break;
      case "PLEASE":
        rw = point(0.06 + 0.12 * Math.cos(t * 2 * Math.PI), -0.02 + 0.1 * Math.sin(t * 2 * Math.PI), 0.34);
        rCurl = CURL_OPEN;
        rTilt = 0.7;
        shapes[43] = shapes[44] = 0.35;
        break;
      case "LOVE":
        rw = point(-0.18, 0.02, 0.34);
        lw = point(0.18, 0.02, 0.34);
        rCurl = CURL_FIST;
        lCurl = CURL_FIST;
        rTilt = 0.7;
        lTilt = -0.7;
        shapes[43] = shapes[44] = 0.7;
        break;
      case "GOOD":
        rw = point(0.36, 0.06 + 0.12 * pulse, 0.42);
        rCurl = CURL_THUMBS_UP;
        pitch = 0.18 * pulse;
        shapes[43] = shapes[44] = 0.6;
        break;
      case "HAPPY":
        rw = point(0.18, -0.14 + 0.24 * doublePulse, 0.36);
        lw = point(-0.18, -0.14 + 0.24 * doublePulse, 0.36);
        rCurl = CURL_OPEN;
        lCurl = CURL_OPEN;
        rTilt = 0.6;
        lTilt = -0.6;
        shapes[43] = shapes[44] = 0.8;
        break;
      case "TIRED":
        rw = point(0.24, 0.06 - 0.22 * t, 0.34);
        lw = point(-0.24, 0.06 - 0.22 * t, 0.34);
        rCurl = CURL_BUNCH;
        lCurl = CURL_BUNCH;
        pitch = 0.2 * t;
        shapes[8] = shapes[9] = 0.55 * t;
        break;
      case "HUNGRY":
        rw = point(0.06, 0.12 - 0.32 * t, 0.34);
        rCurl = CURL_CUP;
        rTilt = 0.75;
        break;
      case "YES":
        rw = point(0.38, -0.1 + 0.09 * wave, 0.36);
        rTilt = 0.24 * wave;
        rCurl = CURL_FIST;
        pitch = 0.26 * wave;
        break;
      case "NO":
        rw = point(0.4 + 0.1 * wave, 0.06, 0.34);
        rCurl = [0.7, 0.25 * pulse, 0.25 * pulse, 1.3, 1.3];
        yaw = 0.48 * wave;
        shapes[0] = shapes[1] = 0.45;
        break;
      case "QUESTION":
        rw = point(0.46 + 0.06 * waveSlow, -0.02, 0.44);
        lw = point(-0.46 - 0.06 * waveSlow, -0.02, 0.44);
        rCurl = CURL_OPEN;
        lCurl = CURL_OPEN;
        rTilt = -0.65;
        lTilt = 0.65;
        shapes[0] = shapes[1] = 0.6;
        break;
      case "NUM_0":
      case "NUM_1":
      case "NUM_2":
      case "NUM_3":
      case "NUM_4":
      case "NUM_5":
      case "NUM_6":
      case "NUM_7":
      case "NUM_8":
      case "NUM_9":
      case "NUM_10": {
        const digit = Number(concept.slice(4));
        rw = point(0.38, 0.16 + 0.04 * pulse, 0.42);
        rCurl = numberCurls(digit);
        rTilt = digit === 10 ? 0.35 * wave : 0;
        break;
      }
    }

    // Apply sentence-level NMM facial grammar overlay onto synthetic clips
    if (hasNeg) {
      yaw = concept === "NO" ? yaw : 0.32 * wave;
      shapes[0] = Math.max(shapes[0], 0.45);
      shapes[1] = Math.max(shapes[1], 0.45);
    }
    if (hasWh) {
      shapes[0] = Math.max(shapes[0], 0.65);
      shapes[1] = Math.max(shapes[1], 0.65);
    } else if (hasYn) {
      shapes[2] = Math.max(shapes[2], 0.72);
      shapes[3] = Math.max(shapes[3], 0.65);
      shapes[4] = Math.max(shapes[4], 0.65);
    }

    const body = [
      point(0, 0.44, 0.19),
      point(0, 0.13),
      point(-0.075, 0.49, 0.14),
      point(0.075, 0.49, 0.14),
      point(-0.2, 0.45),
      point(0.2, 0.45),
      point(-0.5, 0),
      point(0.5, 0),
      point(-0.63, (lw.y - 0.45) / 2, 0.09),
      point(0.69, (rw.y - 0.44) / 2, 0.12),
      lw,
      rw,
      point(0, -1.22),
    ];

    return {
      timestampMs: (i * 1000) / 24,
      has3d: true,
      body,
      leftHand: buildHand(lw, lCurl, lTilt, true),
      rightHand: buildHand(rw, rCurl, rTilt, false),
      arkitBlendshapes: shapes,
      headRot6d: [
        Math.cos(yaw),
        0,
        -Math.sin(yaw),
        Math.sin(yaw) * Math.sin(pitch),
        Math.cos(pitch),
        Math.cos(yaw) * Math.sin(pitch),
      ],
    };
  });
}

function tokenizeGlossItem(raw: string): string[] {
  const cleaned = raw
    .trim()
    .normalize("NFKC")
    .replace(/[’‘ʼ]/g, "'")
    .replace(/[.,!?;:()[\]{}"，。！？；：、（）【】「」]+/g, " ");
  if (!cleaned) return [];

  const out: string[] = [];
  for (const part of cleaned.split(/\s+/)) {
    if (!part) continue;
    // Pure ASCII / alphanumeric token
    if (/^[A-Za-z0-9'-]+$/.test(part)) {
      const lower = part.toLowerCase();
      if (!FILLER_TOKENS.has(lower)) out.push(part);
      continue;
    }
    // Mixed or CJK string: greedily extract known multi-char compounds, ASCII runs, or single CJK chars
    let cursor = 0;
    while (cursor < part.length) {
      const slice = part.slice(cursor);
      const asciiMatch = slice.match(/^[A-Za-z0-9'-]+/);
      if (asciiMatch) {
        const tok = asciiMatch[0];
        if (!FILLER_TOKENS.has(tok.toLowerCase())) out.push(tok);
        cursor += tok.length;
        continue;
      }
      const compound = CJK_COMPOUNDS.find((c) => slice.startsWith(c));
      if (compound) {
        if (!FILLER_TOKENS.has(compound)) out.push(compound);
        cursor += compound.length;
        continue;
      }
      const ch = slice[0];
      if (!FILLER_TOKENS.has(ch) && /[\u3400-\u9fff]/.test(ch)) {
        out.push(ch);
      }
      cursor += 1;
    }
  }
  return out;
}

function findPersonalEntryForToken(
  token: string,
  concept: IllustratedConcept | null,
  signLanguage: string,
  entries: readonly PhraseEntry[],
): PhraseEntry | undefined {
  const norm = normalizePhraseLabel(token);
  const personal = entries.filter(
    (e) => e.signLanguage === signLanguage && !e.id.startsWith("demo-") && e.clips.length > 0,
  );
  if (!personal.length) return undefined;

  // 1. Direct normalized label or glossHint match
  const direct = personal.find(
    (e) =>
      normalizePhraseLabel(e.meaningYue) === norm ||
      normalizePhraseLabel(e.meaningZh) === norm ||
      normalizePhraseLabel(e.meaningEn) === norm ||
      e.glossHint
        .split(/\s+/)
        .map((g) => normalizePhraseLabel(g))
        .includes(norm),
  );
  if (direct) return direct;

  // 2. Semantic concept match (e.g. token "DINNER" -> concept "EAT" -> personal "食飯" entry!)
  if (concept) {
    return personal.find((e) => {
      const keys = [
        e.meaningYue,
        e.meaningZh,
        e.meaningEn,
        ...e.glossHint.split(/\s+/),
      ]
        .map((v) => ALIAS_TO_CONCEPT.get(normalizePhraseLabel(v)))
        .filter(Boolean);
      return keys.includes(concept);
    });
  }
  return undefined;
}

export interface ComposedStep {
  gloss: string;
  canonicalKey: string;
  source: "personal" | "starter" | "synthetic" | "unmapped";
  clip: CanonicalPoseClip | null;
}

export interface ComposedPlayback {
  mode: "exact" | "composed" | "blocked_high_stakes" | "none";
  clips: CanonicalPoseClip[];
  steps: ComposedStep[];
  unmappedGlosses: string[];
  hasPersonal: boolean;
  hasSynthetic: boolean;
}

export interface ComposeSignOptions {
  text: string;
  signLanguage: string;
  glossSequence: readonly string[];
  nmmTags?: readonly NmmTag[];
  isHighStakes: boolean;
  entries: readonly PhraseEntry[];
  exactMatches?: readonly PhraseEntry[];
}

/**
 * Resolves a message + sign plan into playable 3D clips:
 * 1. Exact enrolled matches always win verbatim (personal clips or exact starters).
 * 2. High-stakes messages without an exact enrolled clip stay Caption-Only for safety.
 * 3. Everyday messages compose a gloss-level sequence prioritizing personal signs,
 *    falling back to clearly-labeled illustrative family gestures + NMM facial grammar.
 */
export function composeSignPlayback(opts: ComposeSignOptions): ComposedPlayback {
  const {
    text,
    signLanguage,
    glossSequence,
    nmmTags = [],
    isHighStakes,
    entries,
    exactMatches = [],
  } = opts;

  // 1. Exact full-message match always wins
  if (exactMatches.length > 0) {
    const clips = exactMatches.map((e) => e.clips[0]);
    const steps: ComposedStep[] = exactMatches.map((e) => ({
      gloss: e.glossHint || e.meaningEn || e.meaningYue,
      canonicalKey: e.id,
      source: e.clips[0].provenance.source === "synthetic" ? "starter" : "personal",
      clip: e.clips[0],
    }));
    return {
      mode: "exact",
      clips,
      steps,
      unmappedGlosses: [],
      hasPersonal: steps.some((s) => s.source === "personal"),
      hasSynthetic: steps.some((s) => s.source !== "personal"),
    };
  }

  // 2. High-stakes safety gate: never synthesize approximate gestures for medical/legal/emergency text
  if (isHighStakes) {
    return {
      mode: "blocked_high_stakes",
      clips: [],
      steps: [],
      unmappedGlosses: [],
      hasPersonal: false,
      hasSynthetic: false,
    };
  }

  // 3. Tokenize gloss sequence (or raw text when glossSequence is empty)
  const rawTokens =
    glossSequence.length > 0
      ? glossSequence.flatMap(tokenizeGlossItem)
      : tokenizeGlossItem(text);

  if (!rawTokens.length) {
    return {
      mode: "none",
      clips: [],
      steps: [],
      unmappedGlosses: [],
      hasPersonal: false,
      hasSynthetic: false,
    };
  }

  const steps: ComposedStep[] = [];
  const clips: CanonicalPoseClip[] = [];
  const unmappedGlosses: string[] = [];
  let lastCanonicalKey: string | null = null;

  for (let idx = 0; idx < rawTokens.length; idx++) {
    const token = rawTokens[idx];
    const norm = normalizePhraseLabel(token);
    if (!norm) continue;
    const concept = ALIAS_TO_CONCEPT.get(norm) ?? null;

    // Prioritize personal recorded clip for this token/concept
    const personal = findPersonalEntryForToken(token, concept, signLanguage, entries);
    if (personal) {
      const key = `personal:${personal.id}`;
      if (key === lastCanonicalKey) continue;
      lastCanonicalKey = key;
      const clip = personal.clips[0];
      clips.push(clip);
      steps.push({
        gloss: token.toUpperCase(),
        canonicalKey: key,
        source: "personal",
        clip,
      });
      continue;
    }

    if (concept) {
      const key = `concept:${concept}`;
      if (key === lastCanonicalKey) continue;
      lastCanonicalKey = key;
      // Apply question brow cues mainly on the final sign; apply negation headshake across the negated/final signs
      const isLast = idx === rawTokens.length - 1;
      const stepNmm: NmmTag[] = [];
      if (nmmTags.includes("[HEADSHAKE_NEG]")) stepNmm.push("[HEADSHAKE_NEG]");
      if (isLast) {
        if (nmmTags.includes("[BROW_FURROW_WH_Q]")) stepNmm.push("[BROW_FURROW_WH_Q]");
        else if (nmmTags.includes("[BROW_UP_YN_Q]")) stepNmm.push("[BROW_UP_YN_Q]");
      }
      const clip = normalizeHolisticFrames(
        synthesizeConceptFrames(concept, stepNmm),
        {
          clipId: `composed-${concept.toLowerCase()}-${idx}`,
          signLanguage,
          provenance: {
            source: "synthetic",
            extractorVersion: "opendeaf-gloss-preview-v1",
            license: "apache-2.0",
            allowPublicTraining: false,
            allowCommercialRedistribution: true,
          },
        },
      );
      clips.push(clip);
      steps.push({
        gloss: token.toUpperCase(),
        canonicalKey: key,
        source: "synthetic",
        clip,
      });
      continue;
    }

    unmappedGlosses.push(token.toUpperCase());
    steps.push({
      gloss: token.toUpperCase(),
      canonicalKey: `unmapped:${norm}`,
      source: "unmapped",
      clip: null,
    });
  }

  if (!clips.length) {
    return {
      mode: "none",
      clips: [],
      steps,
      unmappedGlosses,
      hasPersonal: false,
      hasSynthetic: false,
    };
  }

  return {
    mode: "composed",
    clips,
    steps,
    unmappedGlosses,
    hasPersonal: steps.some((s) => s.source === "personal"),
    hasSynthetic: steps.some((s) => s.source === "synthetic"),
  };
}
