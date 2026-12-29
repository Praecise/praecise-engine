//! Safe wrapper around multimodal (MTMD) functionality in llama.cpp.
//!
//! This module provides Rust bindings for llama.cpp's multimodal support,
//! allowing processing of text, image, and audio inputs through a unified interface.
//!
//! # Warning
//! This API is experimental and subject to breaking changes.
use std::ffi::{CStr, CString};
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::slice;

use crate::context::LlamaContext;
use crate::model::LlamaModel;
use crate::token::LlamaToken;

/// Input chunk types for multimodal data
///
/// # Examples
///
/// ```
/// use llama_cpp_2::mtmd::MtmdInputChunkType;
///
/// let text_chunk = MtmdInputChunkType::Text;
/// let image_chunk = MtmdInputChunkType::Image;
/// let audio_chunk = MtmdInputChunkType::Audio;
///
/// assert_eq!(text_chunk, MtmdInputChunkType::Text);
/// assert_eq!(text_chunk, llama_cpp_sys_2::MTMD_INPUT_CHUNK_TYPE_TEXT.into());
/// assert_ne!(text_chunk, image_chunk);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum MtmdInputChunkType {
    /// Text input chunk
    Text = llama_cpp_sys_2::MTMD_INPUT_CHUNK_TYPE_TEXT as _,
    /// Image input chunk
    Image = llama_cpp_sys_2::MTMD_INPUT_CHUNK_TYPE_IMAGE as _,
    /// Audio input chunk
    Audio = llama_cpp_sys_2::MTMD_INPUT_CHUNK_TYPE_AUDIO as _,
}

impl From<llama_cpp_sys_2::mtmd_input_chunk_type> for MtmdInputChunkType {
    fn from(chunk_type: llama_cpp_sys_2::mtmd_input_chunk_type) -> Self {
        match chunk_type {
            llama_cpp_sys_2::MTMD_INPUT_CHUNK_TYPE_TEXT => MtmdInputChunkType::Text,
            llama_cpp_sys_2::MTMD_INPUT_CHUNK_TYPE_IMAGE => MtmdInputChunkType::Image,
            llama_cpp_sys_2::MTMD_INPUT_CHUNK_TYPE_AUDIO => MtmdInputChunkType::Audio,
            _ => panic!("Unknown MTMD input chunk type: {chunk_type}"),
        }
    }
}

/// Configuration parameters for MTMD context
///
/// # Examples
///
/// ```
/// use llama_cpp_2::mtmd::{MtmdContextParams, mtmd_default_marker};
/// use std::ffi::CString;
///
/// let params = MtmdContextParams {
///     use_gpu: false,
///     print_timings: true,
///     n_threads: 4,
///     media_marker: CString::new(mtmd_default_marker()).unwrap(),
///     image_min_tokens: -1,
///     image_max_tokens: -1,
///     ..MtmdContextParams::default()
/// };
/// ```
#[derive(Debug, Clone)]
pub struct MtmdContextParams {
    /// Whether to use GPU acceleration
    pub use_gpu: bool,
    /// Whether to print timing information
    pub print_timings: bool,
    /// Number of threads to use for processing
    pub n_threads: i32,
    /// Media marker string used to identify media positions in text
    pub media_marker: CString,
    /// Minimum number of tokens used to represent an image.
    /// Controls the visual token budget lower bound. Use -1 for the model default.
    /// Gemma 4 supported budgets: 70, 140, 280, 560, 1120.
    pub image_min_tokens: i32,
    /// Maximum number of tokens used to represent an image.
    /// Controls the visual token budget upper bound. Use -1 for the model default.
    /// Lower values reduce memory and compute at the cost of visual detail.
    /// Gemma 4 supported budgets: 70, 140, 280, 560, 1120.
    pub image_max_tokens: i32,
    /// Flash attention policy of the projector graphs. `AUTO` enables it where the backend
    /// supports it, which on GPU computes attention with half-precision keys and values;
    /// `DISABLED` keeps attention in full precision.
    pub flash_attn_type: llama_cpp_sys_2::llama_flash_attn_type,
}

impl Default for MtmdContextParams {
    fn default() -> Self {
        unsafe { llama_cpp_sys_2::mtmd_context_params_default() }.into()
    }
}

impl MtmdContextParams {
    /// Turn the projector's flash attention on or off (rather than leaving the choice to the backend).
    #[must_use]
    pub fn with_flash_attention(mut self, enabled: bool) -> Self {
        self.flash_attn_type = if enabled {
            llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_ENABLED
        } else {
            llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_DISABLED
        };
        self
    }
}

impl From<&MtmdContextParams> for llama_cpp_sys_2::mtmd_context_params {
    fn from(params: &MtmdContextParams) -> Self {
        let mut context = unsafe { llama_cpp_sys_2::mtmd_context_params_default() };
        let MtmdContextParams {
            use_gpu,
            print_timings,
            n_threads,
            media_marker,
            image_min_tokens,
            image_max_tokens,
            flash_attn_type,
        } = params;

        context.use_gpu = *use_gpu;
        context.print_timings = *print_timings;
        context.n_threads = *n_threads;
        context.media_marker = media_marker.as_ptr();
        context.image_min_tokens = *image_min_tokens;
        context.image_max_tokens = *image_max_tokens;
        context.flash_attn_type = *flash_attn_type;

        context
    }
}

impl From<llama_cpp_sys_2::mtmd_context_params> for MtmdContextParams {
    fn from(params: llama_cpp_sys_2::mtmd_context_params) -> Self {
        Self {
            use_gpu: params.use_gpu,
            print_timings: params.print_timings,
            n_threads: params.n_threads,
            media_marker: unsafe { CStr::from_ptr(params.media_marker) }.to_owned(),
            image_min_tokens: params.image_min_tokens,
            image_max_tokens: params.image_max_tokens,
            flash_attn_type: params.flash_attn_type,
        }
    }
}

/// Text input configuration
///
/// # Examples
///
/// ```
/// use llama_cpp_2::mtmd::MtmdInputText;
///
/// let input = MtmdInputText {
///     text: "Describe this image.".to_string(),
///     add_special: true,
///     parse_special: true,
/// };
/// ```
#[derive(Debug, Clone)]
pub struct MtmdInputText {
    /// The input text string
    pub text: String,
    /// Whether to add special tokens
    pub add_special: bool,
    /// Whether to parse special tokens
    pub parse_special: bool,
}

/// Safe wrapper around `mtmd_context`.
///
/// This represents an initialized multimodal context that can process
/// text, images, and audio through llama.cpp's multimodal interface.
///
/// The context keeps a raw pointer to the text model it was built for, so it
/// must be dropped before that model (see [`Self::init_from_file`]). It may be
/// moved to another thread but not shared between threads: encoding and
/// evaluation mutate its C state through `&self`.
#[derive(Debug)]
pub struct MtmdContext {
    pub(crate) context: NonNull<llama_cpp_sys_2::mtmd_context>,
}

// The context is owned by exactly one thread at a time. It is not `Sync`:
// `encode_chunk` and the helpers write into it through a shared reference.
unsafe impl Send for MtmdContext {}

impl MtmdContext {
    /// Initialize MTMD context from a multimodal projection file.
    ///
    /// # Arguments
    ///
    /// * `mmproj_path` - Path to the multimodal projection file
    /// * `text_model` - Reference to the text model
    /// * `params` - Configuration parameters for the MTMD context
    ///
    /// # Returns
    ///
    /// Returns `Ok(MtmdContext)` on success, or `Err(MtmdInitError)` on failure.
    ///
    /// # Errors
    ///
    /// This function will return an error if:
    /// - The path cannot be converted to a C string
    /// - The underlying C function returns null (indicating initialization failure)
    ///
    /// # Safety
    ///
    /// The returned context holds a pointer into `text_model` without a
    /// borrow, because hosts keep the model and its projector side by side in
    /// one struct. The caller must drop the context before `text_model`.
    pub unsafe fn init_from_file(
        mmproj_path: &str,
        text_model: &LlamaModel,
        params: &MtmdContextParams,
    ) -> Result<Self, MtmdInitError> {
        let path_cstr = CString::new(mmproj_path)?;
        let ctx_params = llama_cpp_sys_2::mtmd_context_params::from(params);

        let context = unsafe {
            llama_cpp_sys_2::mtmd_init_from_file(
                path_cstr.as_ptr(),
                text_model.model.as_ptr(),
                ctx_params,
            )
        };

        let context = NonNull::new(context).ok_or(MtmdInitError::NullResult)?;
        Ok(Self { context })
    }

    /// Check whether non-causal attention mask is needed before `llama_decode`.
    #[must_use]
    pub fn decode_use_non_causal(&self) -> bool {
        unsafe {
            llama_cpp_sys_2::mtmd_decode_use_non_causal(self.context.as_ptr(), std::ptr::null())
        }
    }

    /// Check whether the current model uses M-RoPE for `llama_decode`.
    ///
    /// M-RoPE (Multimodal Rotary Position Embedding) affects how positions
    /// are calculated for multimodal inputs.
    #[must_use]
    pub fn decode_use_mrope(&self) -> bool {
        unsafe { llama_cpp_sys_2::mtmd_decode_use_mrope(self.context.as_ptr()) }
    }

    /// Check whether the current model supports vision input.
    #[must_use]
    pub fn support_vision(&self) -> bool {
        unsafe { llama_cpp_sys_2::mtmd_support_vision(self.context.as_ptr()) }
    }

    /// Check whether the current model supports audio input.
    #[must_use]
    pub fn support_audio(&self) -> bool {
        unsafe { llama_cpp_sys_2::mtmd_support_audio(self.context.as_ptr()) }
    }

    /// Get audio sample rate in Hz (e.g., 16000 for Whisper).
    /// Returns None if audio is not supported.
    #[must_use]
    pub fn get_audio_sample_rate(&self) -> Option<u32> {
        let rate = unsafe { llama_cpp_sys_2::mtmd_get_audio_sample_rate(self.context.as_ptr()) };
        (rate > 0).then_some(rate.unsigned_abs())
    }

    /// Backward-compatible alias for the audio sample rate getter.
    #[must_use]
    pub fn get_audio_bitrate(&self) -> Option<u32> {
        self.get_audio_sample_rate()
    }

    /// Tokenize input text and bitmaps into chunks.
    ///
    /// The input text must contain media markers (default: `<__media__>`) that will be
    /// replaced with the corresponding bitmap data from the `bitmaps` array.
    /// The number of bitmaps must equal the number of markers in the text.
    ///
    /// # Arguments
    ///
    /// * `text` - Text input configuration containing the text and tokenization options
    /// * `bitmaps` - Array of bitmaps (images/audio) to replace markers with
    ///
    /// # Returns
    ///
    /// Returns `Ok(MtmdInputChunks)` containing the tokenized chunks on success.
    ///
    /// # Errors
    ///
    /// * `BitmapCountMismatch` - Number of bitmaps doesn't match number of markers
    /// * `ImagePreprocessingError` - Error occurred during image preprocessing
    /// * `UnknownError` - Other tokenization error occurred
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use llama_cpp_2::mtmd::*;
    /// # fn example(ctx: &MtmdContext, bitmap: &MtmdBitmap) -> Result<(), Box<dyn std::error::Error>> {
    /// let text = MtmdInputText {
    ///     text: "Here is an image: <__media__>\nDescribe it.".to_string(),
    ///     add_special: true,
    ///     parse_special: true,
    /// };
    /// let chunks = ctx.tokenize(text, &[bitmap])?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn tokenize(
        &self,
        text: MtmdInputText,
        bitmaps: &[&MtmdBitmap],
    ) -> Result<MtmdInputChunks, MtmdTokenizeError> {
        let chunks = MtmdInputChunks::new();
        let text_cstring = CString::new(text.text)?;
        let input_text = llama_cpp_sys_2::mtmd_input_text {
            text: text_cstring.as_ptr(),
            text_len: text_cstring.as_bytes().len(),
            add_special: text.add_special,
            parse_special: text.parse_special,
        };

        // Create bitmap pointers
        let bitmap_ptrs: Vec<*const llama_cpp_sys_2::mtmd_bitmap> = bitmaps
            .iter()
            .map(|b| b.bitmap.as_ptr().cast_const())
            .collect();

        let result = unsafe {
            llama_cpp_sys_2::mtmd_tokenize(
                self.context.as_ptr(),
                chunks.chunks.as_ptr(),
                &raw const input_text,
                bitmap_ptrs.as_ptr().cast_mut(),
                bitmaps.len(),
            )
        };

        match result {
            0 => Ok(chunks),
            1 => Err(MtmdTokenizeError::BitmapCountMismatch),
            2 => Err(MtmdTokenizeError::ImagePreprocessingError),
            _ => Err(MtmdTokenizeError::UnknownError(result)),
        }
    }

    /// Encode a chunk for image/audio processing.
    ///
    /// This function processes image or audio chunks by encoding them into
    /// embeddings that can be used by the language model. The embeddings
    /// can be retrieved using `get_output_embeddings()`.
    ///
    /// # Arguments
    ///
    /// * `chunk` - The input chunk to encode (should be image or audio type)
    ///
    /// # Returns
    ///
    /// Returns `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// Returns `MtmdEncodeError::EncodeFailure` if encoding fails.
    pub fn encode_chunk(&self, chunk: &MtmdInputChunk) -> Result<(), MtmdEncodeError> {
        let result = unsafe {
            llama_cpp_sys_2::mtmd_encode_chunk(self.context.as_ptr(), chunk.chunk.as_ptr())
        };

        if result == 0 {
            Ok(())
        } else {
            Err(MtmdEncodeError::EncodeFailure(result))
        }
    }
}

impl Drop for MtmdContext {
    fn drop(&mut self) {
        unsafe { llama_cpp_sys_2::mtmd_free(self.context.as_ptr()) }
    }
}

/// Safe wrapper around `mtmd_bitmap`.
///
/// Represents bitmap data for images or audio that can be processed
/// by the multimodal system. For images, data is stored in RGB format.
/// For audio, data is stored as PCM F32 samples.
///
/// Not `Clone`: the handle owns the C bitmap and frees it on drop, so a
/// copied handle would free it twice.
#[derive(Debug)]
pub struct MtmdBitmap {
    pub(crate) bitmap: NonNull<llama_cpp_sys_2::mtmd_bitmap>,
}

// Reads go through `&self` and never mutate; the one mutation, `set_id`,
// takes `&mut self`.
unsafe impl Send for MtmdBitmap {}
unsafe impl Sync for MtmdBitmap {}

impl MtmdBitmap {
    /// Create a bitmap from image data in RGB format.
    ///
    /// # Arguments
    ///
    /// * `nx` - Width of the image in pixels
    /// * `ny` - Height of the image in pixels
    /// * `data` - Image data in RGBRGBRGB... format (must be exactly `nx * ny * 3` bytes)
    ///
    /// # Returns
    ///
    /// Returns `Ok(MtmdBitmap)` on success.
    ///
    /// # Errors
    ///
    /// * `InvalidDataSize` - Data length doesn't match `nx * ny * 3`
    /// * `NullResult` - Underlying C function returned null
    ///
    /// # Examples
    ///
    /// ```
    /// use llama_cpp_2::mtmd::MtmdBitmap;
    ///
    /// // Create a 2x2 red image
    /// let red_pixel = [255, 0, 0]; // RGB values for red
    /// let image_data = red_pixel.repeat(4); // 2x2 = 4 pixels
    ///
    /// let bitmap = MtmdBitmap::from_image_data(2, 2, &image_data);
    /// assert!(bitmap.is_ok());
    /// ```
    pub fn from_image_data(nx: u32, ny: u32, data: &[u8]) -> Result<Self, MtmdBitmapError> {
        // In usize and checked: `nx * ny * 3` in u32 wraps for large
        // dimensions, and a wrapped size that happened to equal the buffer
        // length would let the C side read `nx * ny * 3` real bytes past it.
        let expected = (nx as usize)
            .checked_mul(ny as usize)
            .and_then(|n| n.checked_mul(3));
        if expected != Some(data.len()) {
            return Err(MtmdBitmapError::InvalidDataSize);
        }

        let bitmap = unsafe { llama_cpp_sys_2::mtmd_bitmap_init(nx, ny, data.as_ptr()) };

        let bitmap = NonNull::new(bitmap).ok_or(MtmdBitmapError::NullResult)?;
        Ok(Self { bitmap })
    }

    /// Create a bitmap from audio data in PCM F32 format.
    ///
    /// # Arguments
    ///
    /// * `data` - Audio samples as 32-bit floating point values
    ///
    /// # Returns
    ///
    /// Returns `Ok(MtmdBitmap)` on success.
    ///
    /// # Errors
    ///
    /// * `NullResult` - Underlying C function returned null
    ///
    /// # Examples
    ///
    /// ```
    /// use llama_cpp_2::mtmd::MtmdBitmap;
    ///
    /// // Create a simple sine wave audio sample
    /// let audio_data: Vec<f32> = (0..100)
    ///     .map(|i| (i as f32 * 0.1).sin())
    ///     .collect();
    ///
    /// let bitmap = MtmdBitmap::from_audio_data(&audio_data);
    /// // Note: This will likely fail without proper MTMD context setup
    /// ```
    pub fn from_audio_data(data: &[f32]) -> Result<Self, MtmdBitmapError> {
        let bitmap =
            unsafe { llama_cpp_sys_2::mtmd_bitmap_init_from_audio(data.len(), data.as_ptr()) };

        let bitmap = NonNull::new(bitmap).ok_or(MtmdBitmapError::NullResult)?;
        Ok(Self { bitmap })
    }

    /// Create a bitmap from a file.
    ///
    /// Supported formats:
    /// - Images: formats supported by `stb_image` (jpg, png, bmp, gif, etc.)
    /// - Audio: formats supported by miniaudio (wav, mp3, flac)
    ///
    /// Audio files are auto-detected based on magic bytes.
    ///
    /// # Arguments
    ///
    /// * `ctx` - MTMD context for processing
    /// * `path` - Path to the image or audio file
    /// * `placeholder` - If `true`, build a data-less bitmap (dimensions/length only, with no
    ///   decoded pixels or audio samples) — useful for counting tokens without loading the media.
    ///   If `false`, decode and load the actual data.
    ///
    /// # Returns
    ///
    /// Returns `Ok(MtmdBitmap)` on success.
    ///
    /// # Errors
    ///
    /// * `CStringError` - Path contains null bytes
    /// * `NullResult` - File could not be loaded or processed
    ///
    /// This function is thread-safe.
    pub fn from_file(
        ctx: &MtmdContext,
        path: &str,
        placeholder: bool,
    ) -> Result<Self, MtmdBitmapError> {
        let path_cstr = CString::new(path)?;
        // This helper now returns a wrapper struct (bitmap + an optional video
        // decoding context) instead of a bare pointer. `video_ctx` is only set
        // when MTMD_VIDEO is enabled at compile time; this crate does not build
        // with it on, so it is always null here and only the bitmap matters.
        let wrapper = unsafe {
            llama_cpp_sys_2::mtmd_helper_bitmap_init_from_file(
                ctx.context.as_ptr(),
                path_cstr.as_ptr(),
                placeholder,
                // Upstream default options; video decoding is not built here.
                llama_cpp_sys_2::mtmd_helper_init_opt_default(),
            )
        };

        let bitmap = NonNull::new(wrapper.bitmap).ok_or(MtmdBitmapError::NullResult)?;
        Ok(Self { bitmap })
    }

    /// Create a bitmap from a buffer containing file data.
    ///
    /// Supported formats:
    /// - Images: formats supported by `stb_image` (jpg, png, bmp, gif, etc.)
    /// - Audio: formats supported by miniaudio (wav, mp3, flac)
    ///
    /// Audio files are auto-detected based on magic bytes.
    ///
    /// # Arguments
    ///
    /// * `ctx` - MTMD context for processing
    /// * `data` - Buffer containing the file data
    /// * `placeholder` - If `true`, build a data-less bitmap (dimensions/length only, with no
    ///   decoded pixels or audio samples) — useful for counting tokens without loading the media.
    ///   If `false`, decode and load the actual data.
    ///
    /// # Returns
    ///
    /// Returns `Ok(MtmdBitmap)` on success.
    ///
    /// # Errors
    ///
    /// * `NullResult` - Buffer could not be processed
    ///
    /// This function is thread-safe.
    pub fn from_buffer(
        ctx: &MtmdContext,
        data: &[u8],
        placeholder: bool,
    ) -> Result<Self, MtmdBitmapError> {
        // See the comment in `from_file`: this returns a wrapper struct now, and
        // `video_ctx` is always null since MTMD_VIDEO is not enabled in this build.
        let wrapper = unsafe {
            llama_cpp_sys_2::mtmd_helper_bitmap_init_from_buf(
                ctx.context.as_ptr(),
                data.as_ptr(),
                data.len(),
                placeholder,
                // Upstream default options; video decoding is not built here.
                llama_cpp_sys_2::mtmd_helper_init_opt_default(),
            )
        };

        let bitmap = NonNull::new(wrapper.bitmap).ok_or(MtmdBitmapError::NullResult)?;
        Ok(Self { bitmap })
    }

    /// Get bitmap width in pixels.
    #[must_use]
    pub fn nx(&self) -> u32 {
        unsafe { llama_cpp_sys_2::mtmd_bitmap_get_nx(self.bitmap.as_ptr()) }
    }

    /// Get bitmap height in pixels.
    #[must_use]
    pub fn ny(&self) -> u32 {
        unsafe { llama_cpp_sys_2::mtmd_bitmap_get_ny(self.bitmap.as_ptr()) }
    }

    /// Get bitmap data as a byte slice.
    ///
    /// For images: RGB format with length `nx * ny * 3`
    /// For audio: PCM F32 format with length `n_samples * 4`
    #[must_use]
    pub fn data(&self) -> &[u8] {
        let ptr = unsafe { llama_cpp_sys_2::mtmd_bitmap_get_data(self.bitmap.as_ptr()) };
        let len = unsafe { llama_cpp_sys_2::mtmd_bitmap_get_n_bytes(self.bitmap.as_ptr()) };
        unsafe { slice::from_raw_parts(ptr, len) }
    }

    /// Check if this bitmap contains audio data (vs image data).
    #[must_use]
    pub fn is_audio(&self) -> bool {
        unsafe { llama_cpp_sys_2::mtmd_bitmap_is_audio(self.bitmap.as_ptr()) }
    }

    /// Get the bitmap's optional ID string.
    ///
    /// Bitmap ID is useful for KV cache tracking and can e.g. be calculated
    /// based on a hash of the bitmap data.
    #[must_use]
    pub fn id(&self) -> Option<String> {
        let ptr = unsafe { llama_cpp_sys_2::mtmd_bitmap_get_id(self.bitmap.as_ptr()) };
        if ptr.is_null() {
            None
        } else {
            let id = unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned();
            Some(id)
        }
    }

    /// Set the bitmap's ID string.
    ///
    /// Bitmap ID is useful for KV cache tracking and can e.g. be calculated
    /// based on a hash of the bitmap data.
    ///
    /// # Arguments
    ///
    /// * `id` - The ID string to set
    ///
    /// # Errors
    ///
    /// Returns an error if the ID string contains null bytes.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use llama_cpp_2::mtmd::MtmdBitmap;
    /// # fn example(bitmap: &mut MtmdBitmap) -> Result<(), Box<dyn std::error::Error>> {
    /// bitmap.set_id("image_001")?;
    /// assert_eq!(bitmap.id(), Some("image_001".to_string()));
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_id(&mut self, id: &str) -> Result<(), std::ffi::NulError> {
        let id_cstr = CString::new(id)?;
        unsafe {
            llama_cpp_sys_2::mtmd_bitmap_set_id(self.bitmap.as_ptr(), id_cstr.as_ptr());
        }
        Ok(())
    }

    /// Mark this bitmap as a video frame. Projectors that merge frames over
    /// time (a temporal patch of two frames) merge it with an adjacent
    /// mergeable bitmap when the two markers follow each other in the prompt;
    /// an unmarked bitmap is a still picture.
    pub fn set_mergeable(&mut self, mergeable: bool) {
        unsafe { llama_cpp_sys_2::mtmd_bitmap_set_mergeable(self.bitmap.as_ptr(), mergeable) }
    }
}

impl Drop for MtmdBitmap {
    fn drop(&mut self) {
        unsafe { llama_cpp_sys_2::mtmd_bitmap_free(self.bitmap.as_ptr()) }
    }
}

/// Safe wrapper around `mtmd_input_chunks`.
///
/// This is a collection of input chunks created from tokenizing text and media.
/// The chunks represent the tokenized input that can be processed by the model,
/// with text chunks containing tokens and media chunks containing embeddings.
#[derive(Debug)]
pub struct MtmdInputChunks {
    pub(crate) chunks: NonNull<llama_cpp_sys_2::mtmd_input_chunks>,
}

impl Default for MtmdInputChunks {
    fn default() -> Self {
        Self::new()
    }
}

impl MtmdInputChunks {
    /// Create a new empty input chunks collection
    /// # Panics
    /// This function will panic if the underlying llama.cpp function returns null,
    /// which should not happen.
    ///
    /// # Examples
    ///
    /// ```
    /// use llama_cpp_2::mtmd::MtmdInputChunks;
    ///
    /// let chunks = MtmdInputChunks::new();
    /// assert_eq!(chunks.len(), 0);
    /// assert!(chunks.is_empty());
    /// ```
    #[must_use]
    pub fn new() -> Self {
        let chunks = unsafe { llama_cpp_sys_2::mtmd_input_chunks_init() };
        let chunks = NonNull::new(chunks).unwrap();
        Self { chunks }
    }

    /// Get the number of chunks
    #[must_use]
    pub fn len(&self) -> usize {
        unsafe { llama_cpp_sys_2::mtmd_input_chunks_size(self.chunks.as_ptr()) }
    }

    /// Check if chunks collection is empty
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get a chunk by index. The chunk is borrowed from this collection and
    /// cannot outlive it; [`MtmdInputChunk::copy`] makes an owned one.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<MtmdInputChunk<'_>> {
        if index >= self.len() {
            return None;
        }

        let chunk_ptr =
            unsafe { llama_cpp_sys_2::mtmd_input_chunks_get(self.chunks.as_ptr(), index) };

        // Note: We don't own this chunk, it's owned by the chunks collection
        NonNull::new(chunk_ptr.cast_mut()).map(|ptr| MtmdInputChunk {
            chunk: ptr,
            owned: false,
            _owner: PhantomData,
        })
    }

    /// Evaluate the chunk at `index` alone: decode a text chunk, or encode a
    /// media chunk and decode its embeddings, into `seq_id` from `n_past` on.
    ///
    /// Returns the new `n_past`. This lets a caller evaluate a prompt chunk by
    /// chunk, skipping the chunks a cache already holds.
    ///
    /// # Errors
    ///
    /// `MtmdEvalError::EvalFailure` when the index is out of range, or when
    /// encoding or decoding fails.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_chunk(
        &self,
        index: usize,
        mtmd_ctx: &MtmdContext,
        llama_ctx: &mut LlamaContext,
        n_past: llama_cpp_sys_2::llama_pos,
        seq_id: llama_cpp_sys_2::llama_seq_id,
        n_batch: i32,
        logits_last: bool,
    ) -> Result<llama_cpp_sys_2::llama_pos, MtmdEvalError> {
        let Some(chunk) = self.get(index) else {
            return Err(MtmdEvalError::EvalFailure(-1));
        };
        let mut new_n_past: llama_cpp_sys_2::llama_pos = 0;
        let result = unsafe {
            llama_cpp_sys_2::mtmd_helper_eval_chunk_single(
                mtmd_ctx.context.as_ptr(),
                llama_ctx.context.as_ptr(),
                chunk.chunk.as_ptr(),
                n_past,
                seq_id,
                n_batch,
                logits_last,
                &raw mut new_n_past,
            )
        };
        if result == 0 {
            Ok(new_n_past)
        } else {
            Err(MtmdEvalError::EvalFailure(result))
        }
    }

    /// Get total number of tokens across all chunks.
    ///
    /// This is useful for keeping track of KV cache size.
    #[must_use]
    pub fn total_tokens(&self) -> usize {
        unsafe { llama_cpp_sys_2::mtmd_helper_get_n_tokens(self.chunks.as_ptr()) }
    }

    /// Get total position count across all chunks.
    ///
    /// This is useful to keep track of `n_past`. Normally `n_pos` equals `n_tokens`,
    /// but for M-RoPE it is different.
    #[must_use]
    pub fn total_positions(&self) -> i32 {
        unsafe { llama_cpp_sys_2::mtmd_helper_get_n_pos(self.chunks.as_ptr()) }
    }

    /// Evaluate chunks using the multimodal context and LLAMA context.
    ///
    /// This helper function automatically:
    /// 1. Runs `llama_decode()` on text chunks
    /// 2. Runs `mtmd_encode()` on image chunks, then `mtmd_get_output_embd()` and then `llama_decode()`
    ///
    /// If any of the `mtmd_encode()` or `llama_decode()` calls return non-zero, the function
    /// stops and forwards the error.
    ///
    /// # Arguments
    ///
    /// * `mtmd_ctx` - The multimodal context
    /// * `llama_ctx` - The LLAMA context
    /// * `n_past` - Current position in the sequence
    /// * `seq_id` - Sequence ID for the batch
    /// * `n_batch` - Batch size for processing
    /// * `logits_last` - Whether to compute logits for the last token only
    ///
    /// # Returns
    ///
    /// Returns the new `n_past` value on success.
    ///
    /// # Errors
    ///
    /// Returns `MtmdEvalError::EvalFailure` if any encoding or decoding operation fails.
    ///
    /// This function is NOT thread-safe.
    pub fn eval_chunks(
        &self,
        mtmd_ctx: &MtmdContext,
        llama_ctx: &mut LlamaContext,
        n_past: llama_cpp_sys_2::llama_pos,
        seq_id: llama_cpp_sys_2::llama_seq_id,
        n_batch: i32,
        logits_last: bool,
    ) -> Result<llama_cpp_sys_2::llama_pos, MtmdEvalError> {
        let mut new_n_past: llama_cpp_sys_2::llama_pos = 0;

        let result = unsafe {
            llama_cpp_sys_2::mtmd_helper_eval_chunks(
                mtmd_ctx.context.as_ptr(),
                llama_ctx.context.as_ptr(),
                self.chunks.as_ptr(),
                n_past,
                seq_id,
                n_batch,
                logits_last,
                &raw mut new_n_past,
            )
        };

        if result == 0 {
            Ok(new_n_past)
        } else {
            Err(MtmdEvalError::EvalFailure(result))
        }
    }
}

impl Drop for MtmdInputChunks {
    fn drop(&mut self) {
        unsafe { llama_cpp_sys_2::mtmd_input_chunks_free(self.chunks.as_ptr()) }
    }
}

/// Safe wrapper around `mtmd_input_chunk`.
///
/// Represents a single chunk of input data, which can be either text tokens,
/// image tokens, or audio tokens. The chunk type determines what kind of
/// data and operations are available.
///
/// A chunk from [`MtmdInputChunks::get`] borrows the collection it came from
/// (`'a`); an owned copy from [`Self::copy`] is `'static`.
#[derive(Debug)]
pub struct MtmdInputChunk<'a> {
    pub(crate) chunk: NonNull<llama_cpp_sys_2::mtmd_input_chunk>,
    owned: bool,
    _owner: PhantomData<&'a MtmdInputChunks>,
}

impl MtmdInputChunk<'_> {
    /// Get the type of this chunk
    #[must_use]
    pub fn chunk_type(&self) -> MtmdInputChunkType {
        let chunk_type = unsafe { llama_cpp_sys_2::mtmd_input_chunk_get_type(self.chunk.as_ptr()) };
        MtmdInputChunkType::from(chunk_type)
    }

    /// Get text tokens from this chunk.
    ///
    /// Only valid for text chunks. Returns `None` for image or audio chunks.
    ///
    /// # Returns
    ///
    /// Returns `Some(&[LlamaToken])` for text chunks, `None` otherwise.
    #[must_use]
    pub fn text_tokens(&self) -> Option<&[LlamaToken]> {
        if self.chunk_type() != MtmdInputChunkType::Text {
            return None;
        }

        let mut n_tokens = 0usize;
        let tokens_ptr = unsafe {
            llama_cpp_sys_2::mtmd_input_chunk_get_tokens_text(
                self.chunk.as_ptr(),
                &raw mut n_tokens,
            )
        };

        if tokens_ptr.is_null() || n_tokens == 0 {
            None
        } else {
            unsafe {
                Some(slice::from_raw_parts(
                    tokens_ptr.cast::<LlamaToken>(),
                    n_tokens,
                ))
            }
        }
    }

    /// Get the number of tokens in this chunk
    #[must_use]
    pub fn n_tokens(&self) -> usize {
        unsafe { llama_cpp_sys_2::mtmd_input_chunk_get_n_tokens(self.chunk.as_ptr()) }
    }

    /// Get the number of positions in this chunk.
    ///
    /// Returns the number of temporal positions (always 1 for M-RoPE, `n_tokens` otherwise).
    #[must_use]
    pub fn n_positions(&self) -> i32 {
        unsafe { llama_cpp_sys_2::mtmd_input_chunk_get_n_pos(self.chunk.as_ptr()) }
    }

    /// Get chunk ID if available.
    ///
    /// Returns `None` for text chunks, may return an ID for image/audio chunks.
    #[must_use]
    pub fn id(&self) -> Option<String> {
        let ptr = unsafe { llama_cpp_sys_2::mtmd_input_chunk_get_id(self.chunk.as_ptr()) };
        if ptr.is_null() {
            None
        } else {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
                .into()
        }
    }

    /// Create a copy of this chunk that you own.
    ///
    /// This is useful if you want to use custom logic to handle the chunk
    /// (e.g., KV cache management) by moving the chunk ownership to your own code.
    /// Remember to ensure the copied chunk is properly freed when you're done with it.
    ///
    /// # Returns
    ///
    /// Returns an owned copy of the chunk.
    ///
    /// # Errors
    ///
    /// Returns `MtmdInputChunkError::NullResult` if copying fails.
    pub fn copy(&self) -> Result<MtmdInputChunk<'static>, MtmdInputChunkError> {
        let chunk = unsafe { llama_cpp_sys_2::mtmd_input_chunk_copy(self.chunk.as_ptr()) };
        let chunk = NonNull::new(chunk).ok_or(MtmdInputChunkError::NullResult)?;
        Ok(MtmdInputChunk {
            chunk,
            owned: true,
            _owner: PhantomData,
        })
    }
}

impl Drop for MtmdInputChunk<'_> {
    fn drop(&mut self) {
        if self.owned {
            unsafe { llama_cpp_sys_2::mtmd_input_chunk_free(self.chunk.as_ptr()) }
        }
    }
}

/// Get the default media marker string.
///
/// Returns the default marker used to identify media positions in text
/// (typically `"<__media__>"`). This marker should be used in your input text
/// to indicate where media content should be inserted.
///
/// # Returns
///
/// Returns the default media marker as a string slice.
///
/// # Examples
///
/// ```
/// use llama_cpp_2::mtmd::mtmd_default_marker;
///
/// let marker = mtmd_default_marker();
/// assert!(!marker.is_empty());
///
/// let text = format!("Describe this image: {}", marker);
/// assert!(text.contains(marker));
/// ```
#[must_use]
pub fn mtmd_default_marker() -> &'static str {
    unsafe {
        let c_str = llama_cpp_sys_2::mtmd_default_marker();
        CStr::from_ptr(c_str).to_str().unwrap_or("<__media__>")
    }
}

// Error types
/// Errors that can occur when initializing MTMD context
#[derive(thiserror::Error, Debug)]
pub enum MtmdInitError {
    /// Failed to create `CString` from input
    #[error("Failed to create CString: {0}")]
    CStringError(#[from] std::ffi::NulError),
    /// MTMD context initialization returned null
    #[error("MTMD context initialization returned null")]
    NullResult,
}

/// Errors that can occur when working with MTMD bitmaps
#[derive(thiserror::Error, Debug)]
pub enum MtmdBitmapError {
    /// Failed to create `CString` from input
    #[error("Failed to create CString: {0}")]
    CStringError(#[from] std::ffi::NulError),
    /// Invalid data size for bitmap
    #[error("Invalid data size for bitmap")]
    InvalidDataSize,
    /// Bitmap creation returned null
    #[error("Bitmap creation returned null")]
    NullResult,
}

/// Errors that can occur when working with MTMD input chunks collections
#[derive(thiserror::Error, Debug)]
pub enum MtmdInputChunksError {
    /// Input chunks creation returned null
    #[error("Input chunks creation returned null")]
    NullResult,
}

/// Errors that can occur when working with individual MTMD input chunks
#[derive(thiserror::Error, Debug)]
pub enum MtmdInputChunkError {
    /// Input chunk operation returned null
    #[error("Input chunk operation returned null")]
    NullResult,
}

/// Errors that can occur during tokenization
#[derive(thiserror::Error, Debug)]
pub enum MtmdTokenizeError {
    /// Number of bitmaps does not match number of markers in text
    #[error("Number of bitmaps does not match number of markers")]
    BitmapCountMismatch,
    /// Image preprocessing error occurred
    #[error("Image preprocessing error")]
    ImagePreprocessingError,
    /// Text contains characters that cannot be converted to C string
    #[error("Failed to create CString from text: {0}")]
    CStringError(#[from] std::ffi::NulError),
    /// Unknown error occurred during tokenization
    #[error("Unknown error: {0}")]
    UnknownError(i32),
}

/// Errors that can occur during encoding
#[derive(thiserror::Error, Debug)]
pub enum MtmdEncodeError {
    /// Encode operation failed
    #[error("Encode failed with code: {0}")]
    EncodeFailure(i32),
}

/// Errors that can occur during evaluation
#[derive(thiserror::Error, Debug)]
pub enum MtmdEvalError {
    /// Evaluation operation failed
    #[error("Eval failed with code: {0}")]
    EvalFailure(i32),
}

/// The kind of audio a multimodal projector generates, if any.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtmdGenAudioType {
    /// The projector does not generate audio.
    None,
    /// The projector speaks (or sings) the text it is given.
    Text,
    /// The projector speaks the reply of the model it is paired with,
    /// conditioned on that model's turn rather than on raw text.
    Reply,
    /// The projector answers an audio stream while it listens to it.
    Duplex,
}

impl MtmdContext {
    /// Whether F32 matrix products of every encoder and generator run in full
    /// FP32 on a backend that otherwise rounds them to a narrower format (TF32
    /// tensor ops on CUDA), as [`LlamaContext::set_fp32_gemm`] for a context.
    /// No effect on other backends. Off by default.
    pub fn set_fp32_gemm(&self, fp32: bool) {
        unsafe { llama_cpp_sys_2::mtmd_set_fp32_gemm(self.context.as_ptr(), fp32) }
    }

    /// Decode `codes` (frame-major, `per_frame` codes each) to a waveform with
    /// the projector's waveform decoder, `window` frames per call with its
    /// state carried between calls, as a stream would be decoded. Returns the
    /// sample rate and the mono samples.
    ///
    /// # Errors
    ///
    /// When the projector does not decode codes, a code is out of range, or the
    /// backend fails.
    pub fn decode_codes(
        &self,
        codes: &[i32],
        per_frame: usize,
        window: usize,
    ) -> Result<(u32, Vec<f32>), MtmdGenAudioError> {
        if per_frame == 0 || window == 0 || codes.len() % per_frame != 0 {
            return Err(MtmdGenAudioError::Step(-1));
        }
        let info = unsafe { llama_cpp_sys_2::mtmd_gen_audio_get_info(self.context.as_ptr()) };
        let rate = u32::try_from(info.sample_rate).map_err(|_| MtmdGenAudioError::Step(info.sample_rate))?;
        // one decoder state for the whole stream; a fresh state is the cold start
        let state = unsafe {
            llama_cpp_sys_2::mtmd_gen_state_init(
                self.context.as_ptr(),
                llama_cpp_sys_2::mtmd_gen_state_params_default(),
            )
        };
        if state.is_null() {
            return Err(MtmdGenAudioError::Step(-1));
        }
        struct StateGuard(*mut llama_cpp_sys_2::mtmd_gen_state);
        impl Drop for StateGuard {
            fn drop(&mut self) {
                unsafe { llama_cpp_sys_2::mtmd_gen_state_free(self.0) };
            }
        }
        let state = StateGuard(state);
        let mut pcm = Vec::new();
        for chunk in codes.chunks(per_frame * window) {
            let mut frames = chunk.to_vec();
            let mut inp = unsafe { llama_cpp_sys_2::mtmd_gen_inp_default(self.context.as_ptr()) };
            inp.type_ = llama_cpp_sys_2::MTMD_GEN_PROCESS_TYPE_GEN_WAV;
            inp.codes = frames.as_mut_ptr();
            inp.n_codes = frames.len();
            let mut out: llama_cpp_sys_2::mtmd_gen_out = unsafe { std::mem::zeroed() };
            let code = unsafe { llama_cpp_sys_2::mtmd_gen_audio_process(self.context.as_ptr(), state.0, &raw const inp, &raw mut out) };
            if code != 0 {
                return Err(MtmdGenAudioError::Step(code));
            }
            if !out.audio.is_null() && out.n_samples > 0 {
                pcm.extend_from_slice(unsafe { slice::from_raw_parts(out.audio, out.n_samples) });
            }
        }
        Ok((rate, pcm))
    }

    /// The kind of audio this projector generates. Every family is driven
    /// through the same calls, so one the backend adds speaks text here
    /// without a change.
    #[must_use]
    pub fn gen_audio_type(&self) -> MtmdGenAudioType {
        let info = unsafe { llama_cpp_sys_2::mtmd_gen_audio_get_info(self.context.as_ptr()) };
        match info.type_ {
            llama_cpp_sys_2::MTMD_GEN_AUDIO_TYPE_NONE => MtmdGenAudioType::None,
            llama_cpp_sys_2::MTMD_GEN_AUDIO_TYPE_QWEN3OMNI => MtmdGenAudioType::Reply,
            llama_cpp_sys_2::MTMD_GEN_AUDIO_TYPE_MOSHI => MtmdGenAudioType::Duplex,
            _ => MtmdGenAudioType::Text,
        }
    }

    /// Names of the voices that come with the model, its default first.
    #[must_use]
    pub fn voices(&self) -> Vec<String> {
        (0..)
            .map_while(|i| {
                let name = unsafe { llama_cpp_sys_2::mtmd_gen_audio_voice_name(self.context.as_ptr(), i) };
                (!name.is_null()).then(|| unsafe { std::ffi::CStr::from_ptr(name) }.to_string_lossy().into_owned())
            })
            .collect()
    }

    /// The voice `name` that comes with the model (any case), to pass as
    /// [`MtmdGenAudioInput::speaker_reference`]; `None` when it has no such
    /// voice.
    #[must_use]
    pub fn voice(&self, name: &str) -> Option<MtmdBitmap> {
        let name = CString::new(name).ok()?;
        let bitmap = unsafe { llama_cpp_sys_2::mtmd_gen_audio_get_voice(self.context.as_ptr(), name.as_ptr()) };
        NonNull::new(bitmap).map(|bitmap| MtmdBitmap { bitmap })
    }
}

/// What to speak.
#[derive(Debug)]
pub struct MtmdGenAudioInput<'a> {
    /// The text.
    pub text: &'a str,
    /// The voice to speak in: reference audio where the model takes it, or
    /// one of its own from [`MtmdContext::voice`].
    pub speaker_reference: Option<&'a MtmdBitmap>,
    /// Language, where the model takes one.
    pub language: Option<&'a str>,
    /// Top-k for the projector's own sampling.
    pub top_k: i32,
    /// Top-p for the projector's own sampling.
    pub top_p: f32,
    /// Seed for the projector's own sampling.
    pub seed: u32,
}

/// `MTMD_HELPER_GEN_AUDIO_NEEDS_TEXT` from mtmd-helper.h: the step made no
/// frame and waits for more reply text.
const GEN_AUDIO_NEEDS_TEXT: i32 = 2;

/// What a conditioned pipeline speaks about: the user turns its paired
/// reading model answered.
#[derive(Debug)]
pub struct MtmdGenAudioCond<'a> {
    /// The user turns as the reading model saw them, one token per position;
    /// media positions hold the model's placeholder token.
    pub user_tokens: &'a [LlamaToken],
    /// One row of the reading model's inner hidden state per media position,
    /// in order, each `hidden_width` wide.
    pub hidden: &'a [f32],
    /// Width of a hidden row.
    pub hidden_width: usize,
    /// Voice name.
    pub voice: &'a str,
    /// Top-k for the projector's own sampling.
    pub top_k: i32,
    /// Top-p for the projector's own sampling.
    pub top_p: f32,
    /// Seed for the projector's own sampling.
    pub seed: u32,
}

/// One frame step's result.
#[derive(Debug, Clone, Copy)]
pub struct MtmdGenAudioStep {
    /// The hidden state to feed the next step; `None` when no frame was made.
    pub h_state: Option<*const f32>,
    /// The model reached the end of speech.
    pub stop: bool,
    /// No frame was made: the pipeline has spoken all reply text handed to it
    /// so far and needs more (or the end of the reply) first.
    pub needs_text: bool,
}

/// Audio generation over a language-model context and its projector: the
/// prompt is read, then each step turns the backbone's hidden state into one
/// frame of audio features, which are decoded to a waveform in chunks.
///
/// The generator holds raw pointers into the language-model context and the
/// projector; both must outlive it, and the language-model context must not
/// be used for anything else while it runs.
#[derive(Debug)]
pub struct MtmdGenAudio {
    ptr: NonNull<llama_cpp_sys_2::mtmd_helper_gen_audio>,
    // Inputs the backend reads while a generation runs.
    text: CString,
    language: Option<CString>,
}

impl MtmdGenAudio {
    /// A generator over `ctx` (its embeddings output enabled) and `mtmd`.
    ///
    /// # Errors
    ///
    /// When the backend refuses the pair.
    pub fn new(ctx: &mut LlamaContext<'_>, mtmd: &MtmdContext) -> Result<Self, MtmdGenAudioError> {
        let ptr = unsafe { llama_cpp_sys_2::mtmd_helper_gen_audio_init(ctx.context.as_ptr(), mtmd.context.as_ptr()) };
        let ptr = NonNull::new(ptr).ok_or(MtmdGenAudioError::Init)?;
        Ok(Self {
            ptr,
            text: CString::default(),
            language: None,
        })
    }

    /// Start a new generation for `input`, dropping any audio made before.
    ///
    /// # Errors
    ///
    /// When the text holds a NUL byte or the backend refuses the input.
    pub fn set_input(&mut self, input: &MtmdGenAudioInput<'_>) -> Result<(), MtmdGenAudioError> {
        unsafe { llama_cpp_sys_2::mtmd_helper_gen_audio_reset(self.ptr.as_ptr()) };
        self.text = CString::new(input.text)?;
        self.language = input.language.map(CString::new).transpose()?;
        let inp = llama_cpp_sys_2::mtmd_helper_gen_audio_inp {
            seq_id: 0,
            prompt: self.text.as_ptr(),
            prompt_len: input.text.len(),
            n_past: 0,
            out_mode: llama_cpp_sys_2::MTMD_HELPER_GEN_AUDIO_OUT_AUTO,
            speaker_ref: input.speaker_reference.map_or(std::ptr::null_mut(), |b| b.bitmap.as_ptr()),
            speaker_ref_text: std::ptr::null(),
            lang: self.language.as_ref().map_or(std::ptr::null(), |l| l.as_ptr()),
            top_k: input.top_k,
            top_p: input.top_p,
            temp: -1.0, // the model's default frame temperature
            seed: input.seed,
            out_type: llama_cpp_sys_2::MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM,
            speed: 1.0,      // the model's own pace
            loudness: 0.0,   // the model's own loudness
            cfg_scale: 0.0,  // the model's own guidance
            flow_steps: 0,   // the model's own solver steps
            stream: false,
        };
        match unsafe { llama_cpp_sys_2::mtmd_helper_gen_audio_set_input(self.ptr.as_ptr(), &raw const inp) } {
            0 => Ok(()),
            code => Err(MtmdGenAudioError::Step(code)),
        }
    }

    /// Start a generation that speaks the reply to `cond`; the reply arrives
    /// through [`Self::push_text`].
    ///
    /// # Errors
    ///
    /// When the pipeline does not take a reading model's turn, the voice is
    /// unknown, the rows do not match the media positions, or the backend
    /// refuses the input.
    pub fn set_cond(&mut self, cond: &MtmdGenAudioCond<'_>) -> Result<(), MtmdGenAudioError> {
        unsafe { llama_cpp_sys_2::mtmd_helper_gen_audio_reset(self.ptr.as_ptr()) };
        self.text = CString::new(cond.voice)?;
        self.language = None;
        let width = i32::try_from(cond.hidden_width).map_err(|_| MtmdGenAudioError::Step(-1))?;
        let n_hidden = if cond.hidden_width == 0 { 0 } else { cond.hidden.len() / cond.hidden_width };
        if n_hidden * cond.hidden_width != cond.hidden.len() {
            return Err(MtmdGenAudioError::Step(-1));
        }
        let tokens: Vec<llama_cpp_sys_2::llama_token> = cond.user_tokens.iter().map(|t| t.0).collect();
        let inp = llama_cpp_sys_2::mtmd_helper_gen_audio_inp {
            seq_id: 0,
            prompt: std::ptr::null(),
            prompt_len: 0,
            n_past: 0,
            out_mode: llama_cpp_sys_2::MTMD_HELPER_GEN_AUDIO_OUT_AUTO,
            speaker_ref: std::ptr::null_mut(),
            speaker_ref_text: std::ptr::null(),
            lang: std::ptr::null(),
            top_k: cond.top_k,
            top_p: cond.top_p,
            temp: -1.0, // the model's default frame temperature
            seed: cond.seed,
            out_type: llama_cpp_sys_2::MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM,
            speed: 1.0,      // the model's own pace
            loudness: 0.0,   // the model's own loudness
            cfg_scale: 0.0,  // the model's own guidance
            flow_steps: 0,   // the model's own solver steps
            stream: false,
        };
        let c = llama_cpp_sys_2::mtmd_helper_gen_audio_cond {
            tokens: tokens.as_ptr(),
            n_tokens: i32::try_from(tokens.len()).map_err(|_| MtmdGenAudioError::Step(-1))?,
            hidden: if cond.hidden.is_empty() { std::ptr::null() } else { cond.hidden.as_ptr() },
            n_hidden: i32::try_from(n_hidden).map_err(|_| MtmdGenAudioError::Step(-1))?,
            n_hidden_embd: width,
            speaker: self.text.as_ptr(),
        };
        match unsafe { llama_cpp_sys_2::mtmd_helper_gen_audio_set_cond(self.ptr.as_ptr(), &raw const inp, &raw const c) } {
            0 => Ok(()),
            code => Err(MtmdGenAudioError::Step(code)),
        }
    }

    /// Hand over reply tokens as the reading model produces them, including
    /// its end-of-turn token; `done` marks the end of the reply.
    ///
    /// # Errors
    ///
    /// When a token is outside the reading model's vocabulary or the reply
    /// was already complete.
    pub fn push_text(&mut self, tokens: &[LlamaToken], done: bool) -> Result<(), MtmdGenAudioError> {
        let raw: Vec<llama_cpp_sys_2::llama_token> = tokens.iter().map(|t| t.0).collect();
        let n = i32::try_from(raw.len()).map_err(|_| MtmdGenAudioError::Step(-1))?;
        match unsafe { llama_cpp_sys_2::mtmd_helper_gen_audio_push_text(self.ptr.as_ptr(), raw.as_ptr(), n, done) } {
            0 => Ok(()),
            code => Err(MtmdGenAudioError::Step(code)),
        }
    }

    /// Read at most `n_batch` prompt tokens; returns how many remain.
    ///
    /// # Errors
    ///
    /// When the backend fails to decode.
    pub fn step_prompt(&mut self, n_batch: i32) -> Result<usize, MtmdGenAudioError> {
        let left = unsafe { llama_cpp_sys_2::mtmd_helper_gen_audio_step_prompt(self.ptr.as_ptr(), n_batch) };
        usize::try_from(left).map_err(|_| MtmdGenAudioError::Step(left))
    }

    /// Make one frame from the backbone's `sampled` token (if the pipeline
    /// has one) and its hidden state.
    ///
    /// # Errors
    ///
    /// When the backend fails.
    ///
    /// # Safety
    ///
    /// `h_state` must point at a hidden state of the backbone's width that
    /// stays valid for the call: the last output row of the context, or the
    /// state a previous step returned.
    pub unsafe fn step_gen(
        &mut self,
        sampled: Option<LlamaToken>,
        h_state: *const f32,
    ) -> Result<MtmdGenAudioStep, MtmdGenAudioError> {
        let mut out: *const f32 = std::ptr::null();
        let mut stop = false;
        let code = unsafe {
            llama_cpp_sys_2::mtmd_helper_gen_audio_step_gen(
                self.ptr.as_ptr(),
                sampled.map_or(-1, |t| t.0),
                h_state,
                &raw mut out,
                &raw mut stop,
            )
        };
        let needs_text = code == GEN_AUDIO_NEEDS_TEXT;
        if code != 0 && !needs_text {
            return Err(MtmdGenAudioError::Step(code));
        }
        Ok(MtmdGenAudioStep {
            h_state: (!out.is_null()).then_some(out),
            stop,
            needs_text,
        })
    }

    /// Decode the frames still held back, once the last one is made.
    ///
    /// # Errors
    ///
    /// When the backend fails to decode them.
    pub fn flush(&mut self) -> Result<(), MtmdGenAudioError> {
        match unsafe { llama_cpp_sys_2::mtmd_helper_gen_audio_flush(self.ptr.as_ptr()) } {
            0 => Ok(()),
            code => Err(MtmdGenAudioError::Step(code)),
        }
    }

    /// The waveform made so far: its sample rate and its mono samples in
    /// [-1, 1].
    ///
    /// # Errors
    ///
    /// When the backend fails to decode the pending frames.
    pub fn pcm(&mut self) -> Result<(u32, &[f32]), MtmdGenAudioError> {
        let mut rate = 0i32;
        let mut data: *const std::os::raw::c_char = std::ptr::null();
        let mut len = 0usize;
        let mut n = 0i64;
        let code = unsafe {
            llama_cpp_sys_2::mtmd_helper_gen_audio_get_output(
                self.ptr.as_ptr(),
                &raw mut rate,
                &raw mut data,
                &raw mut len,
                &raw mut n,
            )
        };
        if code != 0 {
            return Err(MtmdGenAudioError::Step(code));
        }
        let rate = u32::try_from(rate).map_err(|_| MtmdGenAudioError::Step(rate))?;
        if data.is_null() || n <= 0 {
            return Ok((rate, &[]));
        }
        // The PCM output is the backend's `std::vector<float>` storage handed
        // out as bytes, so it is aligned for `f32`.
        #[allow(clippy::cast_ptr_alignment)]
        let samples = unsafe { slice::from_raw_parts(data.cast::<f32>(), usize::try_from(n).unwrap_or(0)) };
        Ok((rate, samples))
    }
}

impl Drop for MtmdGenAudio {
    fn drop(&mut self) {
        unsafe { llama_cpp_sys_2::mtmd_helper_gen_audio_free(self.ptr.as_ptr()) }
    }
}

/// Errors of audio generation.
#[derive(thiserror::Error, Debug)]
pub enum MtmdGenAudioError {
    /// The backend refused to create a generator.
    #[error("audio generation could not start")]
    Init,
    /// A step failed with the backend's code.
    #[error("audio generation step failed with code {0}")]
    Step(i32),
    /// Text or language held a NUL byte.
    #[error("text holds a NUL byte: {0}")]
    Nul(#[from] std::ffi::NulError),
}
