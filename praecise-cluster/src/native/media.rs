use super::*;
use d::flux3::image::Flux3Image;
use d::wan_video::{Wan22, WanPartition, WanRole};

pub(super) fn serve_media(p: &Profile) -> Result<()> {
    let files = d::CheckpointFiles::new(&p.path);
    let opts = d::LoadOptions {
        precision: p.precision,
        cpu_threads: p.threads as usize,
        device: Some(if p.device == Device::Cpu {
            d::Device::Cpu
        } else {
            d::Device::Auto
        }),
    };
    macro_rules! loaded {
        ($model:expr,$run:expr) => {{
            let model = $model?;
            p.verify_device(model.device())?;
            let hello = p.hello(model.resident_bytes() as u64)?;
            ($run)(model, hello)
        }};
    }
    macro_rules! image {
        ($model:expr, $ty:ty) => {
            loaded!($model, |mut m: $ty, h| images(p, &h, |r| m.generate(r)))
        };
    }
    match p.engine {
        Engine::Flux2 => image!(d::Flux2Klein::load(&files, opts), d::Flux2Klein),
        Engine::Flux3 => loaded!(Flux3Image::load(&files, None, opts), |m: Flux3Image, h| {
            images(p, &h, |r| m.generate(r))
        }),
        Engine::QwenImage => image!(d::QwenImage21::load(&files, opts), d::QwenImage21),
        Engine::QwenEdit => image!(d::QwenImageEdit::load(&files, opts), d::QwenImageEdit),
        Engine::Zimage => image!(d::ZImage::load(&files, opts), d::ZImage),
        Engine::Wan => loaded!(Wan22::load(&files, opts), |mut m: Wan22, h| videos(
            p,
            &h,
            |r, _| m.generate(&r)?.mp4(None)
        )),
        Engine::Cosmos3 => loaded!(d::Cosmos3::load(&files, opts), |mut m: d::Cosmos3, h| {
            videos(p, &h, |r, _| m.generate(&r)?.mp4(None))
        }),
        Engine::WanText | Engine::WanDit | Engine::WanVae => {
            let role = match p.engine {
                Engine::WanText => WanRole::Text,
                Engine::WanDit => WanRole::Denoiser,
                _ => WanRole::Decoder,
            };
            loaded!(
                WanPartition::load(&files, opts, role),
                |m: WanPartition, h| videos(p, &h, |r, b| m.run(&r, &b))
            )
        }
        Engine::Ltx => {
            let m = if p.path.join("text_encoder").is_dir() {
                d::Ltx2Pipeline::load_dir(std::slice::from_ref(&p.path), &p.path, opts)?
            } else {
                d::Ltx2Pipeline::load_sources(std::slice::from_ref(&p.path), opts)?
            };
            p.verify_device(m.device())?;
            videos(
                p,
                &p.hello((m.resident_bytes() + m.host_bytes()) as u64)?,
                |r, _| {
                    let mut job = if p.distilled {
                        d::Ltx2Request::distilled(r.prompt, p.upsample)
                    } else {
                        d::Ltx2Request {
                            prompt: r.prompt,
                            upsample: p.upsample,
                            ..Default::default()
                        }
                    };
                    job.width = r.width as usize;
                    job.height = r.height as usize;
                    job.num_frames = r.num_frames as usize;
                    job.fps = r.fps;
                    job.steps = r.steps as usize;
                    job.seed = r.seed;
                    if !p.distilled {
                        job.video.scale = r.guidance_scale;
                    }
                    m.generate(&job)?.mp4()
                },
            )
        }
        Engine::Trellis => {
            let m = d::Trellis2::load(
                &d::Trellis2Files {
                    root: p.path.clone(),
                },
                opts,
                d::Trellis2Path::R512,
            )?;
            p.verify_device(m.device())?;
            p.serve(&p.hello(m.resident_bytes() as u64)?, |_, task, data, _| {
                let Task::Mesh {
                    width,
                    height,
                    seed,
                } = task
                else {
                    bail!("expected an RGBA image")
                };
                ensure!(
                    data.len() == width as usize * height as usize * 4,
                    "expected width * height * 4 bytes"
                );
                let asset = m.generate(&d::Request3d::new(
                    d::trellis2::RgbaImage {
                        width,
                        height,
                        data,
                    },
                    seed,
                ))?;
                Ok(Output {
                    value: json!({"format":"glb","surface_voxels":asset.surface_voxels}),
                    bytes: asset.glb,
                })
            })
        }
        _ => bail!("wrong profile"),
    }
}

fn images(
    p: &Profile,
    h: &Hello,
    mut generate: impl FnMut(&d::Request) -> d::Result<d::Image>,
) -> Result<()> {
    p.serve(h,|_,task,data,_|{
        let Task::Image{prompt,width,height,steps,guidance,seed}=task else{bail!("expected an image request")};
        let mut references=Vec::new();
        if !data.is_empty(){
            ensure!(data.len()==width as usize*height as usize*3,"expected RGB reference at output dimensions");
            references.push(d::RgbImage{width,height,rgb:data});
        }
        let img=generate(&d::Request{prompt,width,height,steps,seed,guidance_scale:guidance,references})?;
        let mut bytes=format!("P6\n{} {}\n255\n",img.width,img.height).into_bytes();
        bytes.extend(img.rgb);
        Ok(Output{value:json!({"format":"ppm","evaluations":img.evaluations,"denoise_ms":img.timings.denoise_ms}),bytes})
    })
}

fn videos(
    p: &Profile,
    h: &Hello,
    mut generate: impl FnMut(d::VideoRequest, Vec<u8>) -> d::Result<Vec<u8>>,
) -> Result<()> {
    p.serve(h, |phase, task, data, _| {
        let Task::Video {
            prompt,
            width,
            height,
            steps,
            guidance,
            seed,
            frames,
            fps,
        } = task
        else {
            bail!("expected a video request")
        };
        let bytes = generate(
            d::VideoRequest {
                prompt,
                negative_prompt: None,
                image: None,
                width,
                height,
                steps,
                seed,
                guidance_scale: guidance,
                num_frames: frames,
                fps,
            },
            data,
        )?;
        let format = match phase {
            Phase::Encode => "context_f32le",
            Phase::Denoise => "latents_f32le",
            _ => "mp4",
        };
        Ok(Output {
            value: json!({"format":format}),
            bytes,
        })
    })
}
