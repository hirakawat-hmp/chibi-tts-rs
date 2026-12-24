/** 単語の読み。ひらがなかカタカナ */
export type Reading = string | {
  reading: string;
  /** アクセント。声が下がる直前の拍の番号で、下がらなければ 0。省くと推定する。reader が "lexibit" のときだけ効く */
  accent?: number;
};

export interface LoadOptions {
  /** 声の名前。省くと最初の声 */
  voice?: string;
  /** 読みのモデル。既定は "chibi" */
  reader?: "lexibit" | "chibi";
  /** モデルのファイルを置いた場所(URL。Node.js ではフォルダのパスも)。省くと Hugging Face から取る */
  models?: string | URL;
  /** 声のモデル(GGUF)の中身。省くと chibi-tts の公開版 */
  voiceModel?: Uint8Array;
  /** 読みを決めておく単語。表記から読みへの対応。例: { "平川": "ヒラカワ" } */
  words?: Record<string, Reading>;
}

export interface SpeakOptions {
  /** 声の名前。省くと load で選んだ声 */
  voice?: string;
  /** 0.25〜4。既定は 1 */
  speed?: number;
}

export interface StreamOptions extends SpeakOptions {
  /** Markdown の記号を読まない。既定は false */
  markdown?: boolean;
}

/** 音声 */
export class Speech {
  constructor(samples: Float32Array, sampleRate: number);
  /** -1〜1、モノラル */
  readonly samples: Float32Array;
  readonly sampleRate: number;
  /** 長さ(秒) */
  readonly duration: number;
  /** 16ビットの WAV ファイルの中身 */
  toWav(): Uint8Array<ArrayBuffer>;
}

export class ChibiTTS {
  protected constructor();
  static load<T extends typeof ChibiTTS>(this: T, options?: LoadOptions): Promise<T["prototype"]>;
  readonly voices: string[];
  readonly sampleRate: number;
  /** 文章全体を1つの音声にする */
  speak(text: string, options?: SpeakOptions): Promise<Speech>;
  /** 文章を、届いたところから順に音声にする */
  stream(text: string | Iterable<string> | AsyncIterable<string>, options?: StreamOptions): AsyncGenerator<Speech, void>;
  /** モデルのメモリを手放す。このあとは使えない */
  free(): void;
}
