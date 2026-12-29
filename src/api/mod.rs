pub(crate) mod chat;
pub(crate) mod embeddings;
pub(crate) mod generate;
pub(crate) mod models;

pub use self::{chat::Chat, embeddings::Embeddings, generate::Generate, models::Models};
