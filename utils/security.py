from cryptography.fernet import Fernet
import numpy as np, cv2

class secure_module:
    def __init__(self):
        self.key = Fernet.generate_key()
        self.cipher = Fernet(self.key)

    def encrypt_text(self, text):
        return self.cipher.encrypt(text.encode())

    def decrypt_text(self, enc):
        return self.cipher.decrypt(enc).decode()

    def lsb_embed(self, img, secret_text):
        binary = ''.join(format(ord(c),'08b') for c in secret_text)
        total = img.size
        if len(binary) > total:
            raise ValueError("Message too large!")
        flat = img.flatten().astype(np.uint8)
        mask = np.uint8(0b11111110)
        for i in range(len(binary)):
            flat[i] = (flat[i] & mask) | np.uint8(int(binary[i]))
        return flat.reshape(img.shape)
