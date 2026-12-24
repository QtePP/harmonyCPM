import { common } from '@kit.AbilityKit';
import { fileIo as fs } from '@kit.CoreFileKit';
import {
  LlamaEngine, OpenAiServer, ModelInfo, AVAILABLE_MODELS, findModelById, CPM_SERVER_PORT
} from 'harmonycpm';

@Entry
@Component
struct Index {
  @State status: string = 'starting...';
  @State log: string = '';
  private server: OpenAiServer | null = null;
  private loaded: boolean = false;

  aboutToAppear(): void {
    void this.boot();
  }

  private append(s: string): void {
    this.log += s + '\n';
    hilogLine(s);
  }

  private findLocalModel(ctx: common.UIAbilityContext): ModelInfo | null {
    // Prefer a text model (MiniCPM5) that is already in the sandbox.
    const order: string[] = ['minicpm5-2b', 'minicpm5-0.9b', 'minicpm5-15b-a2_5b-les'];
    const ids: string[] = order.slice();
    for (const m of AVAILABLE_MODELS) {
      if (!ids.includes(m.id)) {
        ids.push(m.id);
      }
    }
    for (const id of ids) {
      const m = findModelById(id);
      if (m.id !== id || m.isTts) {
        continue;
      }
      const p = `${LlamaEngine.modelDirFor(ctx, m)}/${m.ggufFileName}`;
      if (fs.accessSync(p)) {
        return m;
      }
    }
    return null;
  }

  private async boot(): Promise<void> {
    const ctx = getContext(this) as common.UIAbilityContext;
    try {
      const engine = LlamaEngine.getInstance(ctx);
      const server = new OpenAiServer(engine, CPM_SERVER_PORT);
      server.setReadyCheck((): boolean => this.loaded);
      await server.start();
      this.server = server;
      this.status = `server listening on 127.0.0.1:${CPM_SERVER_PORT}`;
      this.append(this.status);

      const model = this.findLocalModel(ctx);
      if (model === null) {
        this.append(`no GGUF found under ${LlamaEngine.modelDir(ctx)}/<model-id>/`);
        this.status += ' (no model)';
        return;
      }
      await LlamaEngine.setSelectedModel(ctx, model.id);
      this.append(`loading ${model.id} ...`);
      const dir = LlamaEngine.modelDirFor(ctx, model);
      const mmproj = model.isTextOnly ? null : `${dir}/${model.mmprojFileName}`;
      await engine.loadModel(`${dir}/${model.ggufFileName}`, mmproj, model.moeSlotBank, model.noExtraBufts);
      this.loaded = true;
      server.setModelId(model.id);
      this.status = `ready: ${model.id} on 127.0.0.1:${CPM_SERVER_PORT}`;
      this.append(this.status);
    } catch (e) {
      this.status = `error: ${e}`;
      this.append(this.status);
    }
  }

  build() {
    Column() {
      Text('harmonyCPM demo').fontSize(22).margin({ bottom: 12 })
      Text(this.status).fontSize(14).margin({ bottom: 12 })
      Text(this.log).fontSize(12).fontColor('#666666')
    }
    .width('100%')
    .height('100%')
    .padding(20)
    .alignItems(HorizontalAlign.Start)
  }
}

function hilogLine(s: string): void {
  console.info(`[harmonyCPM demo] ${s}`);
}
