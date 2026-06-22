// AnomalyInspector.java
// ---------------------------------------------------------------------
// Java client for the PatchForge HTTP service.
// Shows how a factory MES / PLC integration would call the inspector:
//
//   java AnomalyInspector http://localhost:8000 shaft ./test.png
//
// Requires only the JDK (no external deps). Uses HttpURLConnection.
// ---------------------------------------------------------------------
import java.io.*;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Base64;

public class AnomalyInspector {

    public static void main(String[] args) throws Exception {
        if (args.length < 3) {
            System.err.println("Usage: java AnomalyInspector <baseUrl> <category> <imagePath>");
            System.exit(2);
        }
        String baseUrl = args[0].replaceAll("/$", "");
        String category = args[1];
        Path image = Path.of(args[2]);

        String boundary = "----LightBoundary" + System.currentTimeMillis();
        HttpURLConnection con = (HttpURLConnection)
            new URL(baseUrl + "/inspect/" + category).openConnection();
        con.setDoOutput(true);
        con.setRequestMethod("POST");
        con.setRequestProperty("Content-Type", "multipart/form-data; boundary=" + boundary);

        byte[] fileBytes = Files.readAllBytes(image);
        try (OutputStream out = con.getOutputStream()) {
            writePart(out, boundary, "file", image.getFileName().toString(), fileBytes);
            out.write(("--" + boundary + "--\r\n").getBytes(StandardCharsets.UTF_8));
        }

        int status = con.getResponseCode();
        String body = readAll(status >= 400 ? con.getErrorStream() : con.getInputStream());
        System.out.println("HTTP " + status);
        System.out.println(body);
        // body contains: category_id, score, threshold, is_ok, is_anomaly,
        //                latency_ms, heatmap_png_b64
    }

    private static void writePart(OutputStream out, String boundary, String name,
                                  String filename, byte[] bytes) throws IOException {
        out.write(("--" + boundary + "\r\n").getBytes(StandardCharsets.UTF_8));
        out.write(("Content-Disposition: form-data; name=\"" + name +
                   "\"; filename=\"" + filename + "\"\r\n").getBytes(StandardCharsets.UTF_8));
        out.write("Content-Type: application/octet-stream\r\n\r\n".getBytes(StandardCharsets.UTF_8));
        out.write(bytes);
        out.write("\r\n".getBytes(StandardCharsets.UTF_8));
    }

    private static String readAll(InputStream in) throws IOException {
        ByteArrayOutputStream buf = new ByteArrayOutputStream();
        byte[] tmp = new byte[8192];
        int n;
        while ((n = in.read(tmp)) > 0) buf.write(tmp, 0, n);
        return buf.toString(StandardCharsets.UTF_8);
    }
}
