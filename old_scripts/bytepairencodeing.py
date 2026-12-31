from importlib.metadata import version
import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")

text = ("akwirw ier")
integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
print(integers)


decoded_text = tokenizer.decode(integers)
print(decoded_text)